"""Generic StoryPipe Series-Repo loader (Single Source of Truth for cast, species, rigs & assets).

Loads character species, rigs, traits/appearance, outfits, known backgrounds, known props,
and known rigs directly from any StoryPipe series repository (e.g. katulu-series, vmd-series,
or a world_bible/ subdirectory) so podclip never relies on hardcoded/guessed character defaults.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml

from .config import DEFAULT_STORYPIPE_PERFORMANCES
from .ingest import slugify_id

if TYPE_CHECKING:
    from .config import PodclipConfig

ASSET_EXTENSIONS = {".svg", ".png", ".jpg", ".jpeg", ".webp", ".json"}
IGNORE_DIR_NAMES = {"history", "samples", "auditions", "previews", "proxy_previews", "qa", "r4", "tmp", "__pycache__"}

# Headings in Markdown character bibles that are structural/meta rather than character entries
NON_CHARACTER_HEADINGS = {
    "tagging-fehler",
    "referenzbilder",
    "lead character",
    "lead characters",
    "named supporting characters",
    "episode-specific registered cast",
    "recurring human archetypes",
    "supporting cast",
    "notes",
    "status",
    "quellen",
    "sources",
    "overview",
    "summary",
    "changelog",
    "references",
    "concept references",
    "szenen-figuren",
    "offizielle referenz-art",
}


@dataclass
class SeriesCharacter:
    character_id: str
    name: str
    aliases: list[str] = field(default_factory=list)
    rig: str = ""
    species: str = ""
    description: str = ""
    appearance: str = ""
    traits: str = ""
    outfits: list[str] = field(default_factory=list)
    voice_profile: str = ""
    voices: dict[str, str] = field(default_factory=dict)
    source_file: str = ""

    def all_names(self) -> list[str]:
        out: list[str] = []
        for candidate in [self.name, self.character_id, *self.aliases]:
            cleaned = (candidate or "").strip()
            if cleaned and cleaned not in out:
                out.append(cleaned)
        return out

    def to_prompt_summary(self) -> str:
        parts: list[str] = []
        if self.species:
            parts.append(f"species={self.species}")
        if self.rig:
            parts.append(f"rig={self.rig}")
        if self.appearance:
            parts.append(f"appearance={self.appearance}")
        elif self.description:
            parts.append(f"description={self.description}")
        if self.traits:
            parts.append(f"traits={self.traits}")
        if self.outfits:
            parts.append(f"outfits={', '.join(self.outfits[:8])}")
        if self.aliases:
            parts.append(f"aliases={', '.join(self.aliases[:5])}")
        return f"- {self.name}: " + ("; ".join(parts) if parts else "(registered character)")

    def to_config_note(self) -> dict[str, Any]:
        return {
            "character_id": self.character_id,
            "name": self.name,
            "aliases": list(self.aliases),
            "rig": self.rig,
            "species": self.species,
            "description": self.description,
            "appearance": self.appearance,
            "traits": self.traits,
            "outfits": list(self.outfits),
            "voice_profile": self.voice_profile,
        }


@dataclass
class SeriesRepoContext:
    repo_path: str
    series_name: str = ""
    series_title: str = ""
    characters: dict[str, SeriesCharacter] = field(default_factory=dict)
    known_backgrounds: dict[str, str] = field(default_factory=dict)
    known_props: dict[str, str] = field(default_factory=dict)
    known_rigs: list[str] = field(default_factory=list)
    allowed_performances: list[str] = field(
        default_factory=lambda: list(DEFAULT_STORYPIPE_PERFORMANCES)
    )
    has_custom_performances: bool = False
    sources_loaded: list[str] = field(default_factory=list)

    def lookup_character(self, name_or_alias: str) -> SeriesCharacter | None:
        key = (name_or_alias or "").strip().lower()
        if not key:
            return None
        for ch in self.characters.values():
            if ch.name.strip().lower() == key or ch.character_id.strip().lower() == key:
                return ch
            for alias in ch.aliases:
                if alias.strip().lower() == key:
                    return ch
        return None

    def character_prompt_block(self) -> str:
        if not self.characters:
            return ""
        return "\n".join(ch.to_prompt_summary() for ch in self.characters.values())


def _load_structured_file(path: Path) -> Any:
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json":
        return json.loads(text)
    return yaml.safe_load(text)


def _strip_md(text: str) -> str:
    cleaned = re.sub(r"\*\*([^*]+)\*\*", r"\1", text)
    cleaned = re.sub(r"\*\*", "", cleaned)
    cleaned = re.sub(r"\*([^*]+)\*", r"\1", cleaned)
    cleaned = re.sub(r"\x60([^\x60]+)\x60", r"\1", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned.strip()


def _clean_species_value(raw: str) -> str:
    """Extract concise canonical species from a Markdown or JSON field."""
    text = _strip_md(raw)
    if not text:
        return ""
    # Split off trailing metadata separated by middot or pipe (e.g. "Schneggl (Background Folk Hero) · Klasse: Bard")
    text = re.split(r"[·|;]", text, maxsplit=1)[0].strip()
    # Drop parenthetical RPG background notes like "(Background Folk Hero)" or "(Outlander)"
    text = re.sub(r"\s*\([^)]*\)\s*", " ", text).strip()
    return re.sub(r"\s+", " ", text).strip(" :-")


def _normalize_rig_id(raw: str) -> str:
    cleaned = (raw or "").strip()
    if not cleaned:
        return ""
    return slugify_id(cleaned)


def _upsert_character(
    chars: dict[str, SeriesCharacter],
    incoming: SeriesCharacter,
    *,
    prefer_existing_core: bool = False,
) -> None:
    """Insert or merge a SeriesCharacter into chars keyed by canonical name."""
    existing_key: str | None = None
    incoming_keys = {k.lower() for k in incoming.all_names()}
    for k, ex in chars.items():
        ex_keys = {n.lower() for n in ex.all_names()}
        if incoming_keys & ex_keys:
            existing_key = k
            break

    if existing_key is None:
        chars[incoming.name] = incoming
        return

    ex = chars[existing_key]
    for alias in incoming.all_names():
        if alias != ex.name and alias not in ex.aliases:
            ex.aliases.append(alias)

    if prefer_existing_core:
        if not ex.rig and incoming.rig:
            ex.rig = incoming.rig
        if not ex.species and incoming.species:
            ex.species = incoming.species
        if not ex.voice_profile and incoming.voice_profile:
            ex.voice_profile = incoming.voice_profile
    else:
        if incoming.rig:
            ex.rig = incoming.rig
        if incoming.species:
            ex.species = incoming.species
        if incoming.voice_profile:
            ex.voice_profile = incoming.voice_profile

    if incoming.description and not ex.description:
        ex.description = incoming.description
    elif incoming.description and incoming.description not in ex.description:
        ex.description = f"{ex.description} | {incoming.description}".strip(" |")

    if incoming.appearance and not ex.appearance:
        ex.appearance = incoming.appearance
    elif incoming.appearance and incoming.appearance not in ex.appearance:
        ex.appearance = f"{ex.appearance} | {incoming.appearance}".strip(" |")

    if incoming.traits and not ex.traits:
        ex.traits = incoming.traits
    elif incoming.traits and incoming.traits not in ex.traits:
        ex.traits = f"{ex.traits} | {incoming.traits}".strip(" |")

    for outfit in incoming.outfits:
        if outfit and outfit not in ex.outfits:
            ex.outfits.append(outfit)
    for lang, vid in incoming.voices.items():
        if lang not in ex.voices and vid:
            ex.voices[lang] = vid


def _parse_character_dict(
    data: dict[str, Any],
    *,
    fallback_id: str = "",
    source_file: str = "",
) -> SeriesCharacter | None:
    if not isinstance(data, dict):
        return None
    cid = str(data.get("character_id") or data.get("id") or fallback_id or "").strip()
    display = str(data.get("display_name") or data.get("name") or cid or "").strip()
    if not display:
        return None

    # Canonical short name: strip parenthetical episode suffixes like "Pharma employee (EP001)"
    short_name = re.sub(r"\s*\([^)]*\)\s*$", "", display).strip() or display
    aliases: list[str] = []
    for raw_alias in (data.get("aliases") or []):
        a = str(raw_alias).strip()
        if a and a != short_name and a not in aliases:
            aliases.append(a)
    if display != short_name and display not in aliases:
        aliases.append(display)
    if cid and cid.lower() != short_name.lower() and cid not in aliases:
        aliases.append(cid)

    voices_raw = data.get("voices") or {}
    voices: dict[str, str] = {}
    if isinstance(voices_raw, dict):
        for k, v in voices_raw.items():
            if v:
                voices[str(k)] = str(v)

    voice_profile = str(data.get("voice_profile") or "").strip()
    if not voice_profile and voices:
        voice_profile = voices.get("de") or voices.get("en") or next(iter(voices.values()))

    outfits_raw = data.get("outfits") or data.get("costumes") or []
    outfits = [str(o).strip() for o in outfits_raw if str(o).strip()] if isinstance(outfits_raw, list) else []

    desc = str(data.get("description") or "").strip()
    if not outfits and desc:
        m = re.search(r"outfits?\s*\(([^)]+)\)", desc, flags=re.IGNORECASE)
        if m:
            outfits = [x.strip() for x in m.group(1).split(",") if x.strip()]

    return SeriesCharacter(
        character_id=cid or slugify_id(short_name.lower()),
        name=short_name,
        aliases=aliases,
        rig=_normalize_rig_id(str(data.get("rig") or "")),
        species=str(data.get("species") or "").strip(),
        description=desc,
        appearance=str(data.get("appearance") or data.get("visual_lock") or "").strip(),
        traits=str(data.get("traits") or data.get("personality") or "").strip(),
        outfits=outfits,
        voice_profile=voice_profile,
        voices=voices,
        source_file=source_file,
    )


def _parse_markdown_character_bible(md_path: Path) -> list[SeriesCharacter]:
    """Parse character entries from a Markdown bible (docs/CHARACTER_BIBLE.md, bible/CHARACTERS.md)."""
    text = md_path.read_text(encoding="utf-8")
    sections: list[tuple[str, list[str]]] = []
    current_heading: str | None = None
    current_lines: list[str] = []

    for line in text.splitlines():
        m = re.match(r"^(#{2,3})\s+(.+?)\s*$", line)
        if m:
            if current_heading is not None:
                sections.append((current_heading, current_lines))
            current_heading = m.group(2).strip()
            current_lines = []
        elif current_heading is not None:
            current_lines.append(line)

    if current_heading is not None:
        sections.append((current_heading, current_lines))

    results: list[SeriesCharacter] = []
    for heading, body_lines in sections:
        clean_h = _strip_md(heading)
        low_h = clean_h.lower()
        if any(low_h == skip or low_h.startswith(skip) for skip in NON_CHARACTER_HEADINGS):
            continue

        # Parse heading like "Faruk (Faruk Eisenbusen) – gespielt von Falk Pyrczek" or "Erzähler / DM"
        head_main = re.split(r"\s+[–—-]\s+", clean_h, maxsplit=1)[0].strip()
        aliases: list[str] = []

        paren_match = re.search(r"\(([^)]+)\)", head_main)
        if paren_match:
            inner = paren_match.group(1).strip()
            if inner:
                aliases.append(inner)
            head_main = re.sub(r"\s*\([^)]*\)", "", head_main).strip()

        if "/" in head_main:
            parts = [p.strip() for p in head_main.split("/") if p.strip()]
            name = parts[0]
            for extra in parts[1:]:
                if extra not in aliases:
                    aliases.append(extra)
        else:
            name = head_main

        if not name:
            continue

        species = ""
        appearance = ""
        rig = ""
        char_id = ""
        voice_profile = ""
        outfits: list[str] = []
        trait_parts: list[str] = []
        desc_parts: list[str] = []

        for raw_line in body_lines:
            stripped = raw_line.strip()
            if not stripped.startswith(("-", "*")):
                continue
            item = stripped.lstrip("-* ").strip()
            if not item:
                continue

            kv = re.match(r"^\*\*([^*:]+):?\*\*:?\s*(.+)$", item) or re.match(r"^([^:]{2,40}):\s*(.+)$", item)
            if kv:
                k_raw = _strip_md(kv.group(1)).lower()
                val_raw = kv.group(2).strip()
                val = _strip_md(val_raw)

                if "spezies" in k_raw or "species" in k_raw:
                    species = _clean_species_value(val_raw)
                    if "·" in val:
                        desc_parts.append(val)
                elif (
                    "aussehen" in k_raw
                    or "visual lock" in k_raw
                    or (k_raw.startswith("appearance") and not k_raw.startswith("appearances"))
                ):
                    appearance = val
                elif "storypipe character id" in k_raw or k_raw == "rig":
                    m_rig = re.search(r"rig\s+\x60?([A-Za-z0-9_.-]+)\x60?", val_raw, flags=re.IGNORECASE)
                    if m_rig:
                        rig = _normalize_rig_id(m_rig.group(1))
                    m_cid = re.search(r"\x60([A-Za-z0-9_.-]+)\x60", val_raw)
                    if m_cid and not char_id:
                        char_id = m_cid.group(1)
                    if k_raw == "rig" and not rig:
                        rig = _normalize_rig_id(val)
                elif "voice id" in k_raw or "voice_profile" in k_raw:
                    m_vid = re.search(r"\x60([A-Za-z0-9_.-]+)\x60", val_raw)
                    if m_vid:
                        voice_profile = m_vid.group(1)
                elif "wardrobe" in k_raw or "outfit" in k_raw or "costume" in k_raw:
                    found_outfits = re.findall(r"\x60([A-Za-z0-9_.-]+)\x60", val_raw)
                    if found_outfits:
                        outfits.extend(found_outfits)
                    else:
                        outfits.extend([x.strip() for x in val.split(",") if x.strip()])
                elif any(tok in k_raw for tok in ("charakter", "personality", "role", "herkunft", "likes", "dislikes", "items")):
                    trait_parts.append(f"{_strip_md(kv.group(1))}: {val}")
                elif "entscheidung" in k_raw:
                    appearance = f"{appearance}; {val}".strip("; ")
                elif "spielleiter" in k_raw or "game master" in k_raw:
                    if "GM" not in aliases and name.lower() != "gm":
                        aliases.append("GM")
                    desc_parts.append(f"{_strip_md(kv.group(1))}: {val}")
                elif "nicht im wiki" in k_raw:
                    desc_parts.append(val)
            else:
                val = _strip_md(item)
                if "spielleiter" in val.lower() or "game master" in val.lower() or "gm" in val.lower():
                    if "GM" not in aliases and name.lower() != "gm":
                        aliases.append("GM")
                    desc_parts.append(val)

        if not (species or appearance or rig or trait_parts or desc_parts):
            continue

        if name.lower() in {"erzähler", "dm", "gm", "narrator"}:
            for a in ("Erzähler", "DM", "GM"):
                if a != name and a not in aliases:
                    aliases.append(a)

        results.append(
            SeriesCharacter(
                character_id=char_id or slugify_id(name.lower()),
                name=name,
                aliases=aliases,
                rig=rig,
                species=species,
                description=" | ".join(desc_parts),
                appearance=appearance,
                traits=" | ".join(trait_parts),
                outfits=outfits,
                voice_profile=voice_profile,
                source_file=str(md_path),
            )
        )

    return results


def _collect_asset_ids(directory: Path, target: dict[str, str]) -> None:
    if not directory.is_dir():
        return
    for entry in sorted(directory.iterdir()):
        if entry.name.startswith(".") or entry.name.startswith("_"):
            continue
        if entry.is_dir():
            if entry.name.lower() in IGNORE_DIR_NAMES:
                continue
            slug = slugify_id(entry.name.lower())
            if slug and slug not in target:
                target[slug] = ""
        elif entry.is_file() and entry.suffix.lower() in ASSET_EXTENSIONS:
            slug = slugify_id(entry.stem.lower())
            if slug and slug not in target:
                target[slug] = ""


def _collect_rig_ids(directory: Path, target: set[str]) -> None:
    if not directory.is_dir():
        return
    for entry in sorted(directory.iterdir()):
        if entry.name.startswith(".") or entry.name.startswith("_"):
            continue
        if entry.is_dir():
            if entry.name.lower() in IGNORE_DIR_NAMES:
                continue
            slug = slugify_id(entry.name.lower())
            if slug:
                target.add(slug)
        elif entry.is_file() and entry.suffix.lower() in ASSET_EXTENSIONS:
            slug = slugify_id(entry.stem.lower())
            if slug:
                target.add(slug)


def load_series_repo(repo_path: Path | str) -> SeriesRepoContext:
    """Inspect a StoryPipe series repository (or world_bible directory) and extract
    characters (species, rigs, appearance, outfits), backgrounds, props, and rigs."""
    root = Path(repo_path).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Series repo directory not found: {root}")

    ctx = SeriesRepoContext(repo_path=str(root))
    search_roots = [root]
    wb_dir = root / "world_bible"
    if wb_dir.is_dir():
        search_roots.append(wb_dir)

    rig_ids: set[str] = set()
    registry_dirs: list[Path] = []
    library_dirs: list[Path] = []

    # 1. Project / series manifests
    for base in search_roots:
        proj_json = base / "storypipe.project.json"
        if proj_json.is_file():
            try:
                proj = json.loads(proj_json.read_text(encoding="utf-8"))
                ctx.sources_loaded.append(str(proj_json))
                if not ctx.series_name and proj.get("name"):
                    ctx.series_name = str(proj["name"])
                if not ctx.series_title and proj.get("title"):
                    ctx.series_title = str(proj["title"])
                paths_cfg = proj.get("paths") or {}
                reg_rel = paths_cfg.get("registry")
                lib_rel = paths_cfg.get("library")
                if reg_rel:
                    registry_dirs.append((base / reg_rel).resolve())
                if lib_rel:
                    library_dirs.append((base / lib_rel).resolve())
                perfs = proj.get("allowed_performances") or proj.get("performances")
                if isinstance(perfs, list) and perfs:
                    ctx.allowed_performances = [str(p).strip() for p in perfs if str(p).strip()]
                    ctx.has_custom_performances = True
            except Exception:
                pass

        for meta_name in (
            "series.json",
            "series.yaml",
            "series.yml",
            "cast.json",
            "cast.yaml",
            "cast.yml",
            "characters.json",
            "characters.yaml",
            "characters.yml",
        ):
            meta_file = base / meta_name
            if not meta_file.is_file():
                continue
            try:
                data = _load_structured_file(meta_file)
                if not isinstance(data, dict):
                    continue
                ctx.sources_loaded.append(str(meta_file))
                if not ctx.series_name and data.get("name"):
                    ctx.series_name = str(data["name"])
                if not ctx.series_title and data.get("title"):
                    ctx.series_title = str(data["title"])

                raw_chars = data.get("characters") or data.get("cast")
                if isinstance(raw_chars, dict):
                    for ck, cv in raw_chars.items():
                        if isinstance(cv, dict):
                            ch = _parse_character_dict(cv, fallback_id=str(ck), source_file=str(meta_file))
                            if ch:
                                _upsert_character(ctx.characters, ch)
                elif isinstance(raw_chars, list):
                    for cv in raw_chars:
                        if isinstance(cv, dict):
                            ch = _parse_character_dict(cv, source_file=str(meta_file))
                            if ch:
                                _upsert_character(ctx.characters, ch)

                raw_bgs = data.get("backgrounds") or data.get("known_backgrounds")
                if isinstance(raw_bgs, dict):
                    for bk, bv in raw_bgs.items():
                        ctx.known_backgrounds[slugify_id(str(bk).lower())] = str(bv or "")
                elif isinstance(raw_bgs, list):
                    for item in raw_bgs:
                        if isinstance(item, dict) and item.get("id"):
                            ctx.known_backgrounds[slugify_id(str(item["id"]).lower())] = str(item.get("description") or "")
                        elif item:
                            ctx.known_backgrounds.setdefault(slugify_id(str(item).lower()), "")

                raw_props = data.get("props") or data.get("known_props")
                if isinstance(raw_props, dict):
                    for pk, pv in raw_props.items():
                        ctx.known_props[slugify_id(str(pk).lower())] = str(pv or "")
                elif isinstance(raw_props, list):
                    for item in raw_props:
                        if isinstance(item, dict) and item.get("id"):
                            ctx.known_props[slugify_id(str(item["id"]).lower())] = str(item.get("description") or "")
                        elif item:
                            ctx.known_props.setdefault(slugify_id(str(item).lower()), "")

                perfs = data.get("allowed_performances") or data.get("performances")
                if isinstance(perfs, list) and perfs:
                    ctx.allowed_performances = [str(p).strip() for p in perfs if str(p).strip()]
                    ctx.has_custom_performances = True
            except Exception:
                pass

    # Default registry/library locations
    for base in search_roots:
        reg_p = (base / "registry").resolve()
        if reg_p.is_dir() and reg_p not in registry_dirs:
            registry_dirs.append(reg_p)
        lib_p = (base / "library").resolve()
        if lib_p.is_dir() and lib_p not in library_dirs:
            library_dirs.append(lib_p)

    # 2. Structured character files in registry/characters/ and characters/
    char_dirs: list[Path] = []
    for rdir in registry_dirs:
        cdir = rdir / "characters"
        if cdir.is_dir() and cdir not in char_dirs:
            char_dirs.append(cdir)
    for base in search_roots:
        cdir = base / "characters"
        if cdir.is_dir() and cdir not in char_dirs:
            char_dirs.append(cdir)

    for cdir in char_dirs:
        for cfile in sorted(cdir.iterdir()):
            if not cfile.is_file() or cfile.suffix.lower() not in {".json", ".yaml", ".yml"}:
                continue
            try:
                data = _load_structured_file(cfile)
                if not isinstance(data, dict):
                    continue
                ch = _parse_character_dict(data, fallback_id=cfile.stem, source_file=str(cfile))
                if ch:
                    _upsert_character(ctx.characters, ch, prefer_existing_core=True)
                    ctx.sources_loaded.append(str(cfile))
                    if ch.rig:
                        rig_ids.add(ch.rig)
            except Exception:
                pass

    # 3. Markdown character bibles (enriches existing characters and adds characters not yet in registry/)
    for base in search_roots:
        for rel in (
            "docs/CHARACTER_BIBLE.md",
            "bible/CHARACTERS.md",
            "CHARACTER_BIBLE.md",
            "CHARACTERS.md",
        ):
            md_path = base / rel
            if md_path.is_file():
                try:
                    md_chars = _parse_markdown_character_bible(md_path)
                    if md_chars:
                        ctx.sources_loaded.append(str(md_path))
                        for ch in md_chars:
                            _upsert_character(ctx.characters, ch, prefer_existing_core=True)
                            if ch.rig:
                                rig_ids.add(ch.rig)
                except Exception:
                    pass

    # 4. Discover backgrounds, props, rigs, and outfits from library/ and assets/
    for ldir in library_dirs:
        for sub in ("series", "starter"):
            _collect_asset_ids(ldir / sub / "backgrounds", ctx.known_backgrounds)
            _collect_asset_ids(ldir / sub / "props", ctx.known_props)
            _collect_rig_ids(ldir / sub / "characters", rig_ids)
        _collect_asset_ids(ldir / "backgrounds", ctx.known_backgrounds)
        _collect_asset_ids(ldir / "props", ctx.known_props)
        _collect_rig_ids(ldir / "hd", rig_ids)
        _collect_rig_ids(ldir / "rigs", rig_ids)

        hd_dir = ldir / "hd"
        if hd_dir.is_dir():
            for ch in ctx.characters.values():
                if not ch.rig:
                    continue
                outfits_dir = hd_dir / ch.rig / "outfits"
                if outfits_dir.is_dir():
                    for item in sorted(outfits_dir.iterdir()):
                        if item.name.startswith("."):
                            continue
                        oname = item.stem if item.is_file() else item.name
                        if oname and oname not in ch.outfits:
                            ch.outfits.append(oname)

    for base in search_roots:
        for bg_rel in ("assets/backgrounds", "backgrounds", "asset_src/bg"):
            _collect_asset_ids(base / bg_rel, ctx.known_backgrounds)
        for prop_rel in ("assets/props", "props", "asset_src/props"):
            _collect_asset_ids(base / prop_rel, ctx.known_props)
        for rig_rel in ("assets/characters", "rigs"):
            _collect_rig_ids(base / rig_rel, rig_ids)

    ctx.known_rigs = sorted(rig_ids)
    if not ctx.series_name:
        ctx.series_name = root.name
    return ctx


def merge_into_config(cfg: PodclipConfig, repo_ctx: SeriesRepoContext) -> PodclipConfig:
    """Merge SeriesRepoContext into PodclipConfig without clobbering explicit user overrides."""
    sp = cfg.storypipe
    sp.series_repo = repo_ctx.repo_path

    if not cfg.podcast_name and (repo_ctx.series_title or repo_ctx.series_name):
        cfg.podcast_name = repo_ctx.series_title or repo_ctx.series_name

    existing_rig_keys_lower = {k.lower() for k in sp.role_rigs}
    existing_notes_lower = {k.lower() for k in sp.character_notes}

    for ch in repo_ctx.characters.values():
        default_rig = ch.rig or slugify_id(f"{ch.character_id or ch.name.lower()}_rig")
        entry: dict[str, str] = {
            "rig": default_rig,
            "species": ch.species or "human",
        }
        if ch.voice_profile:
            entry["voice_profile"] = ch.voice_profile

        if ch.name.lower() not in existing_rig_keys_lower:
            sp.role_rigs[ch.name] = dict(entry)
            existing_rig_keys_lower.add(ch.name.lower())

        for alias in ch.aliases:
            if alias and alias.lower() not in existing_rig_keys_lower:
                sp.role_rigs[alias] = dict(entry)
                existing_rig_keys_lower.add(alias.lower())

        if ch.name.lower() not in existing_notes_lower:
            sp.character_notes[ch.name] = ch.to_config_note()
            existing_notes_lower.add(ch.name.lower())

        if ch.name not in cfg.known_roles:
            cfg.known_roles.append(ch.name)

    existing_bgs = {slugify_id(b.lower()) for b in sp.known_backgrounds if b}
    for bg_id in sorted(repo_ctx.known_backgrounds.keys()):
        if bg_id and bg_id not in existing_bgs:
            sp.known_backgrounds.append(bg_id)
            existing_bgs.add(bg_id)

    existing_props = {slugify_id(p.lower()) for p in sp.known_props if p}
    for prop_id in sorted(repo_ctx.known_props.keys()):
        if prop_id and prop_id not in existing_props:
            sp.known_props.append(prop_id)
            existing_props.add(prop_id)

    existing_rigs = {slugify_id(r.lower()) for r in sp.known_rigs if r}
    for rig_id in repo_ctx.known_rigs:
        if rig_id and rig_id not in existing_rigs:
            sp.known_rigs.append(rig_id)
            existing_rigs.add(rig_id)

    if repo_ctx.has_custom_performances and sp.allowed_performances == list(DEFAULT_STORYPIPE_PERFORMANCES):
        sp.allowed_performances = list(repo_ctx.allowed_performances)

    return cfg


def apply_series_repo(
    cfg: PodclipConfig,
    repo_path: Path | str | None = None,
) -> SeriesRepoContext | None:
    """Load and merge a series repo into cfg if repo_path or cfg.storypipe.series_repo is set."""
    target = str(repo_path).strip() if repo_path is not None else (cfg.storypipe.series_repo or "").strip()
    if not target:
        return None
    repo_ctx = load_series_repo(target)
    merge_into_config(cfg, repo_ctx)
    return repo_ctx
