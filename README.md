# Podclip

Eigenständiges Python-CLI & GitHub Action zur automatischen Podcast- und Video-Clip-Analyse, Cold-Open-Hook-Erkennung und Export für **StoryPipe v3** (v1) sowie **9:16 Video-Clips** (v2-Schnittstelle).

Erste Ziel-Serie: *Verprügelt mit Drachen* (VMD, deutscher DnD-Podcast).

## Architektur-Überblick

```
Input (RSS / MP3 / MP4 / YouTube)
  └─> ingest.py (Temp-Download + ffmpeg Audio-Extraktion, automatisches Cleanup)
        └─> prefilter.py (optional: Energie-/Lach-Peak-Erkennung)
        └─> transcribe.py (mlx-whisper auf Apple Silicon | faster-whisper auf CPU/Actions | mock)
        └─> voices.py (Stufe 1: Voice-DB Embeddings ~2 KB/Sprecher, kein Audio im Repo)
        └─> llm.py (Stufe 2: Rollen-Tagging + Viral-Scoring + Cold-Open-Hooks)
              └─> clip_manifest.json (neutrales Zwischenformat)
                    ├─> Optional: Google Sheet Sync ODER lokaler CSV/JSON-Review
                    └─> Pluggable Exporters:
                          ├─> mode: storypipe (v1): Einzel-WAVs (PCM16 mono 48 kHz) + StoryPipe v3 episode.plan.json + ImportProvider Voice-Registry
                          └─> mode: video_clip (v2-Interface): StoryPipe Word-Chunk-Captions + 9:16 Plan + metadata.json + Webhook (n8n/Metricool)
```

> **Wichtig:** Ganze Podcast-MP3s oder Video-Dateien werden **niemals** ins Repo committed (durch `.gitignore` blockiert). Audio wird immer nur temporär geladen, verarbeitet und wieder gelöscht.

---

## Quickstart (Lokal auf Mac / Apple Silicon Backfill)

### 1. Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[mlx,dev]"
cp .env.example .env
cp config.example.yaml config.yaml
```

Auf Linux/CPU (oder GitHub Actions) stattdessen `pip install -e ".[whisper,sheets]"`.

### 2. Feste Sprecher in Voice-DB anlegen (Stufe 1)

```bash
podclip voice enroll --name "Faruk-Spieler" --role Faruk --audio /pfad/zu/sample_faruk.wav
podclip voice enroll --name "Gumo-Spieler" --role Gumo --audio /pfad/zu/sample_gumo.wav
podclip voice enroll --name "Spielleiter" --role Erzähler --audio /pfad/zu/sample_sl.wav
podclip voice list
```

Gespeichert werden ausschließlich kompakte JSON-Embeddings (~2 KB/Sprecher) unter `voices/`, kein Audio.

### 3. Einzelne Folge analysieren oder Backfill starten

```bash
# Einzelne Datei (Audio oder Video)
podclip analyze --input ./folge_042.mp3 --out ./manifests/ep042.clip_manifest.json

# Lokaler Backfill aus RSS-Feed (mit optionalem lokalem Cache-Ordner)
podclip backfill --rss https://example.com/vmd/feed.xml --out-dir ./manifests --cache-dir ./cache --limit 10
```

### 4. Review & Freigabe (Google Sheet optional oder lokal)

- **Ohne Google Sheet (Standard):** `clip_manifest.json` direkt oder per CSV prüfen (`podclip sheet export-csv` / `podclip sheet import-csv`) und Clips auf `approved` setzen.
- **Mit Google Sheet:** `GOOGLE_SHEET_ID` und `GOOGLE_SERVICE_ACCOUNT_JSON` setzen und:
  ```bash
  podclip sheet sync --manifest ./manifests/ep042.clip_manifest.json --direction push
  podclip sheet sync --manifest ./manifests/ep042.clip_manifest.json --direction pull
  ```

### 5. Export für StoryPipe v3 (oder Video-Clip-Plan)

```bash
# StoryPipe v3 Export (schneidet Einzel-WAVs + episode.plan.json + registry/voices/*.json)
podclip export \
  --manifest ./manifests/ep042.clip_manifest.json \
  --media ./cache/ep042.mp3 \
  --mode storypipe \
  --out ./out/storypipe_ep042

# Video-Clip-Schnittstelle (v2: erzeugt Word-Chunk-Captions + 9:16 Plan + metadata.json)
podclip export \
  --manifest ./manifests/ep042.clip_manifest.json \
  --media ./cache/ep042.mp4 \
  --mode video_clip \
  --out ./out/video_ep042
```

---

## GitHub Action + n8n Trigger (`repository_dispatch`)

Sobald dein n8n-Server eine neue Folge im RSS-Feed erkennt, sendet er einen `POST` an:

```
POST https://api.github.com/repos/iamthamanic/podclip/dispatches
Authorization: Bearer <GITHUB_PAT_WITH_REPO_SCOPE>
Accept: application/vnd.github+json
```

Payload-Beispiel für n8n:

```json
{
  "event_type": "new-episode",
  "client_payload": {
    "rss_url": "https://example.com/vmd/feed.xml",
    "episode_url": "https://cdn.example.com/vmd/folge-105.mp3",
    "episode_id": "vmd_105",
    "title": "VMD Folge 105 - Der Drache im Keller"
  }
}
```

### Benötigte GitHub Repository Secrets

- `LLM_API_KEY` (erforderlich)
- `LLM_BASE_URL` (optional, Default: `https://ollama.com/v1`)
- `LLM_MODEL` (optional, Default: `glm-5.3-flash`)
- `GOOGLE_SHEET_ID` & `GOOGLE_SERVICE_ACCOUNT_JSON` (optional)
- `WEBHOOK_URL` (optional, für n8n / Metricool)

---

## Entwicklung & Tests

```bash
pytest
```
