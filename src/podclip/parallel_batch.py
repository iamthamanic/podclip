"""Parallel batch processing for high-throughput YouTube playlist processing.

Implements staged parallelism:
1. Discovery stage: Fetch YouTube transcripts and run LLM clip scoring in parallel
2. Download stage: Download video sections for selected clips (rate-limited)
3. Render stage: Render final 9:16 clips in parallel with hardware encoding

This enables processing 232 German YouTube episodes (~80 min each) averaging
~20-30 seconds per episode by overlapping stages.
"""
from __future__ import annotations

import logging
import queue
import threading
import time
import traceback
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Callable

logger = logging.getLogger(__name__)


class StageStatus(Enum):
    PENDING = "pending"
    DISCOVERING = "discovering"
    DOWNLOADING = "downloading"
    RENDERING = "rendering"
    COMPLETED = "completed"
    FAILED = "failed"
    SKIPPED = "skipped"


@dataclass
class EpisodeTask:
    """A single episode to process through the pipeline."""
    video_id: str
    video_url: str
    video_title: str
    status: StageStatus = StageStatus.PENDING
    error: str | None = None
    # Results from each stage
    transcript_segments: list | None = None
    clip_candidates: list | None = None
    manifest: Any | None = None
    media_path: Path | None = None
    export_result: Any | None = None
    # Timing
    start_time: float | None = None
    end_time: float | None = None


@dataclass
class PipelineStats:
    """Statistics for the parallel pipeline."""
    total_episodes: int = 0
    completed: int = 0
    failed: int = 0
    skipped: int = 0
    # Stage timing
    discovery_total_seconds: float = 0.0
    download_total_seconds: float = 0.0
    render_total_seconds: float = 0.0
    # Throughput
    start_time: float | None = None
    end_time: float | None = None
    
    @property
    def elapsed_seconds(self) -> float:
        if self.start_time is None:
            return 0.0
        end = self.end_time or time.time()
        return end - self.start_time
    
    @property
    def episodes_per_second(self) -> float:
        if self.elapsed_seconds <= 0:
            return 0.0
        return self.completed / self.elapsed_seconds
    
    @property
    def seconds_per_episode(self) -> float:
        if self.completed <= 0:
            return 0.0
        return self.elapsed_seconds / self.completed


@dataclass
class ParallelPipelineConfig:
    """Configuration for parallel pipeline processing."""
    discovery_workers: int = 3
    download_workers: int = 2  # Conservative to avoid YouTube rate limits
    render_workers: int = 0  # 0 = auto-detect
    llm_concurrency: int = 1
    # Rate limiting
    download_delay_seconds: float = 0.5  # Delay between download starts
    # Queue sizes
    discovery_queue_size: int = 10
    download_queue_size: int = 5
    render_queue_size: int = 5
    # Timeouts
    discovery_timeout_seconds: float = 300.0
    download_timeout_seconds: float = 600.0
    render_timeout_seconds: float = 600.0


class StagedPipeline:
    """A staged parallel pipeline for processing multiple episodes.
    
    The pipeline has three stages:
    1. Discovery: Fetch transcripts (YouTube subs or Whisper) and run LLM scoring
    2. Download: Download video sections for selected clips
    3. Render: Render final 9:16 clips
    
    Each stage runs in parallel, and work flows between stages via queues.
    This allows episode N to be downloading while N+1 is being discovered.
    """
    
    def __init__(
        self,
        config: ParallelPipelineConfig,
        discovery_fn: Callable[[EpisodeTask], EpisodeTask],
        download_fn: Callable[[EpisodeTask], EpisodeTask],
        render_fn: Callable[[EpisodeTask], EpisodeTask],
        *,
        on_episode_complete: Callable[[EpisodeTask], None] | None = None,
        on_episode_error: Callable[[EpisodeTask, str], None] | None = None,
    ):
        self.config = config
        self.discovery_fn = discovery_fn
        self.download_fn = download_fn
        self.render_fn = render_fn
        self.on_episode_complete = on_episode_complete
        self.on_episode_error = on_episode_error
        
        self.stats = PipelineStats()
        self._stop_event = threading.Event()
        self._download_lock = threading.Lock()
        self._last_download_time = 0.0
    
    def process_batch(
        self,
        episodes: list[EpisodeTask],
        *,
        max_episodes: int = 0,
        force: bool = False,
        is_processed_fn: Callable[[str], bool] | None = None,
        mark_processed_fn: Callable[[str], None] | None = None,
    ) -> PipelineStats:
        """Process a batch of episodes through the staged pipeline.
        
        Args:
            episodes: List of EpisodeTask to process.
            max_episodes: Maximum episodes to process (0 = all).
            force: If True, process even if already marked as processed.
            is_processed_fn: Check if episode is already processed.
            mark_processed_fn: Mark episode as processed.
        
        Returns:
            PipelineStats with processing statistics.
        """
        self.stats = PipelineStats(total_episodes=len(episodes))
        self.stats.start_time = time.time()
        
        # Filter episodes
        to_process: list[EpisodeTask] = []
        for ep in episodes:
            if max_episodes and len(to_process) >= max_episodes:
                break
            
            if not force and is_processed_fn and is_processed_fn(ep.video_id):
                ep.status = StageStatus.SKIPPED
                self.stats.skipped += 1
                continue
            
            to_process.append(ep)
        
        if not to_process:
            self.stats.end_time = time.time()
            return self.stats
        
        # Create queues for stage handoff
        discovery_queue: queue.Queue[EpisodeTask] = queue.Queue(maxsize=self.config.discovery_queue_size)
        download_queue: queue.Queue[EpisodeTask] = queue.Queue(maxsize=self.config.download_queue_size)
        render_queue: queue.Queue[EpisodeTask] = queue.Queue(maxsize=self.config.render_queue_size)
        done_queue: queue.Queue[EpisodeTask] = queue.Queue()
        
        # Determine actual render workers
        render_workers = self.config.render_workers
        if render_workers <= 0:
            from .hardware_encode import get_optimal_render_workers
            render_workers = get_optimal_render_workers()
        
        # Start worker threads
        threads: list[threading.Thread] = []
        
        # Discovery workers
        for i in range(self.config.discovery_workers):
            t = threading.Thread(
                target=self._discovery_worker,
                args=(discovery_queue, download_queue),
                name=f"discovery-{i}",
                daemon=True,
            )
            t.start()
            threads.append(t)
        
        # Download workers
        for i in range(self.config.download_workers):
            t = threading.Thread(
                target=self._download_worker,
                args=(download_queue, render_queue),
                name=f"download-{i}",
                daemon=True,
            )
            t.start()
            threads.append(t)
        
        # Render workers
        for i in range(render_workers):
            t = threading.Thread(
                target=self._render_worker,
                args=(render_queue, done_queue, mark_processed_fn),
                name=f"render-{i}",
                daemon=True,
            )
            t.start()
            threads.append(t)
        
        # Enqueue all episodes for discovery
        for ep in to_process:
            ep.start_time = time.time()
            discovery_queue.put(ep)
        
        # Wait for all episodes to complete
        completed = 0
        expected = len(to_process)
        
        while completed < expected and not self._stop_event.is_set():
            try:
                ep = done_queue.get(timeout=1.0)
                completed += 1
                
                if ep.status == StageStatus.COMPLETED:
                    self.stats.completed += 1
                    if self.on_episode_complete:
                        self.on_episode_complete(ep)
                elif ep.status == StageStatus.FAILED:
                    self.stats.failed += 1
                    if self.on_episode_error:
                        self.on_episode_error(ep, ep.error or "Unknown error")
                
                # Log progress
                pct = (completed / expected) * 100
                logger.info(
                    f"Progress: {completed}/{expected} ({pct:.1f}%) - "
                    f"Completed: {self.stats.completed}, Failed: {self.stats.failed}"
                )
                
            except queue.Empty:
                continue
        
        # Signal workers to stop
        self._stop_event.set()
        
        # Wait for workers to finish (with timeout)
        for t in threads:
            t.join(timeout=5.0)
        
        self.stats.end_time = time.time()
        return self.stats
    
    def stop(self) -> None:
        """Signal the pipeline to stop processing."""
        self._stop_event.set()
    
    def _discovery_worker(
        self,
        in_queue: queue.Queue[EpisodeTask],
        out_queue: queue.Queue[EpisodeTask],
    ) -> None:
        """Worker thread for discovery stage."""
        while not self._stop_event.is_set():
            try:
                ep = in_queue.get(timeout=1.0)
            except queue.Empty:
                continue
            
            try:
                ep.status = StageStatus.DISCOVERING
                start = time.time()
                
                ep = self.discovery_fn(ep)
                
                self.stats.discovery_total_seconds += time.time() - start
                out_queue.put(ep)
                
            except Exception as e:
                ep.status = StageStatus.FAILED
                ep.error = f"Discovery failed: {str(e)}\n{traceback.format_exc()}"
                ep.end_time = time.time()
                # Skip to done queue
                out_queue.put(ep)
    
    def _download_worker(
        self,
        in_queue: queue.Queue[EpisodeTask],
        out_queue: queue.Queue[EpisodeTask],
    ) -> None:
        """Worker thread for download stage."""
        while not self._stop_event.is_set():
            try:
                ep = in_queue.get(timeout=1.0)
            except queue.Empty:
                continue
            
            # Skip failed episodes
            if ep.status == StageStatus.FAILED:
                out_queue.put(ep)
                continue
            
            try:
                ep.status = StageStatus.DOWNLOADING
                
                # Rate limiting to avoid YouTube 429/403
                with self._download_lock:
                    elapsed = time.time() - self._last_download_time
                    if elapsed < self.config.download_delay_seconds:
                        time.sleep(self.config.download_delay_seconds - elapsed)
                    self._last_download_time = time.time()
                
                start = time.time()
                ep = self.download_fn(ep)
                self.stats.download_total_seconds += time.time() - start
                
                out_queue.put(ep)
                
            except Exception as e:
                ep.status = StageStatus.FAILED
                ep.error = f"Download failed: {str(e)}\n{traceback.format_exc()}"
                ep.end_time = time.time()
                out_queue.put(ep)
    
    def _render_worker(
        self,
        in_queue: queue.Queue[EpisodeTask],
        out_queue: queue.Queue[EpisodeTask],
        mark_processed_fn: Callable[[str], None] | None,
    ) -> None:
        """Worker thread for render stage."""
        while not self._stop_event.is_set():
            try:
                ep = in_queue.get(timeout=1.0)
            except queue.Empty:
                continue
            
            # Skip failed episodes
            if ep.status == StageStatus.FAILED:
                out_queue.put(ep)
                continue
            
            try:
                ep.status = StageStatus.RENDERING
                start = time.time()
                
                ep = self.render_fn(ep)
                ep.status = StageStatus.COMPLETED
                ep.end_time = time.time()
                
                self.stats.render_total_seconds += time.time() - start
                
                # Mark as processed
                if mark_processed_fn:
                    mark_processed_fn(ep.video_id)
                
                out_queue.put(ep)
                
            except Exception as e:
                ep.status = StageStatus.FAILED
                ep.error = f"Render failed: {str(e)}\n{traceback.format_exc()}"
                ep.end_time = time.time()
                out_queue.put(ep)


class ParallelLLMProcessor:
    """Execute LLM calls with configurable concurrency.
    
    For API mode, this enables parallel chunk processing to speed up
    clip scoring on long episodes.
    """
    
    def __init__(self, concurrency: int = 1, timeout_seconds: float = 180.0):
        self.concurrency = max(1, concurrency)
        self.timeout_seconds = timeout_seconds
    
    def process_chunks(
        self,
        chunks: list[tuple[str, str, str, str, dict | None]],
        process_fn: Callable[[str, str], Any],
    ) -> list[Any]:
        """Process multiple LLM chunks in parallel.
        
        Args:
            chunks: List of (task_id, task_type, system_prompt, user_prompt, metadata).
            process_fn: Function that takes (system_prompt, user_prompt) and returns result.
        
        Returns:
            List of results in the same order as input chunks.
        """
        if self.concurrency <= 1 or len(chunks) <= 1:
            # Sequential processing
            return [process_fn(c[2], c[3]) for c in chunks]
        
        results: dict[int, Any] = {}
        errors: dict[int, Exception] = {}
        
        with ThreadPoolExecutor(max_workers=self.concurrency) as executor:
            futures: dict[Future, int] = {}
            
            for idx, (task_id, task_type, system_prompt, user_prompt, meta) in enumerate(chunks):
                future = executor.submit(process_fn, system_prompt, user_prompt)
                futures[future] = idx
            
            for future in as_completed(futures, timeout=self.timeout_seconds * len(chunks)):
                idx = futures[future]
                try:
                    results[idx] = future.result(timeout=self.timeout_seconds)
                except Exception as e:
                    errors[idx] = e
        
        # Return results in order, raising first error if any
        ordered = []
        for idx in range(len(chunks)):
            if idx in errors:
                raise errors[idx]
            ordered.append(results.get(idx))
        
        return ordered


def run_parallel_discovery(
    episodes: list[EpisodeTask],
    discovery_fn: Callable[[EpisodeTask], EpisodeTask],
    workers: int = 3,
) -> list[EpisodeTask]:
    """Run discovery stage in parallel for multiple episodes.
    
    This is a simpler interface when you don't need the full staged pipeline
    but want parallel transcript fetching and LLM scoring.
    
    Args:
        episodes: Episodes to process.
        discovery_fn: Function to run discovery on each episode.
        workers: Number of parallel workers.
    
    Returns:
        List of processed episodes.
    """
    results: list[EpisodeTask] = []
    
    with ThreadPoolExecutor(max_workers=workers) as executor:
        future_to_ep = {executor.submit(discovery_fn, ep): ep for ep in episodes}
        
        for future in as_completed(future_to_ep):
            ep = future_to_ep[future]
            try:
                result = future.result()
                results.append(result)
            except Exception as e:
                ep.status = StageStatus.FAILED
                ep.error = str(e)
                results.append(ep)
    
    return results
