#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = ["PyGuitarPro>=0.9", "torch>=2.0"]
# ///
"""Build deduplicated, leakage-free Stage 1, Stage 2, and Stage 3 training shards.

Scans raw Guitar Pro files locally in parallel, strictly excludes all Avenged Sevenfold
songs from Stages 1 & 2, deduplicates by sha256 and (artist, normalized song), and writes
compact .pt shards ready for fast Modal GPU streaming.

Example:
    uv run fretformer/build_corpus.py \
      data/raw \
      data/curated-solos \
      data/corpus_v2
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import re
import sys
import time

import guitarpro as gp
import torch

if __package__:
    from . import extract_solos, guitar_tok, tabtex
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import extract_solos
    import guitar_tok
    import tabtex


# Fixed 4-song Avenged Sevenfold evaluation holdout (diverse tempos/styles, always unseen)
FIXED_A7X_HOLDOUT = [
    "seize-the-day",     # 70 BPM melodic ballad solo (direct baseline comparison)
    "bat-country",       # 125 BPM classic harmonic/shred solo
    "gunslinger",        # 83 BPM mid-tempo bend-heavy solo
    "second-heartbeat",  # 90 BPM fast metalcore 16th/32nd shred solo
]

NEARBY_ARTIST_TOKENS = {
    "metallica", "iron-maiden", "megadeth", "pantera", "slayer", "anthrax", "testament",
    "exodus", "judas-priest", "black-sabbath", "ozzy-osbourne", "dio", "rainbow", "deep-purple",
    "guns-n-roses", "slash", "velvet-revolver", "van-halen", "scorpions", "queensryche",
    "trivium", "bullet-for-my-valentine", "killswitch-engage", "as-i-lay-dying", "all-that-remains",
    "atreyu", "parkway-drive", "lamb-of-god", "shadows-fall", "unearth", "slipknot", "stone-sour",
    "disturbed", "godsmack", "breaking-benjamin", "alter-bridge", "creed", "three-days-grace",
    "system-of-a-down", "tool", "alice-in-chains", "soundgarden", "deftones", "korn",
    "children-of-bodom", "in-flames", "arch-enemy", "dark-tranquillity", "at-the-gates",
    "soilwork", "opeth", "mastodon", "gojira", "meshuggah", "periphery", "protest-the-hero",
    "dream-theater", "symphony-x", "liquid-tension-experiment", "helloween", "blind-guardian",
    "sonata-arctica", "stratovarius", "nightwish", "dragonforce", "rhapsody", "angra", "kamelot",
    "yngwie-malmsteen", "steve-vai", "joe-satriani", "paul-gilbert", "racer-x", "marty-friedman",
    "jason-becker", "cacophony", "buckethead", "john-petrucci", "eric-johnson", "gary-moore",
    "randy-rhoads", "zakk-wylde", "black-label-society", "led-zeppelin", "ac-dc", "aerosmith",
    "kiss", "motley-crue", "skid-row", "whitesnake", "dokken", "ratt", "warrant", "def-leppard",
    "bon-jovi", "europe", "thin-lizzy", "motorhead", "accept", "iced-earth", "nevermore",
    "death", "carcass", "kreator", "sepultura", "machine-head", "fear-factory", "cradle-of-filth",
    "dimmu-borgir", "amorphis", "sentenced", "him", "coheed-and-cambria", "muse", "rage-against-the-machine",
    "audioslave", "foo-fighters", "queens-of-the-stone-age", "incubus", "chevelle", "seether",
    "shinedown", "papa-roach", "linkin-park", "rise-against", "my-chemical-romance", "sum-41",
    "blink-182", "green-day", "the-offspring", "red-hot-chili-peppers", "jimi-hendrix",
    "stevie-ray-vaughan", "pink-floyd", "queen", "rush", "dire-straits", "lynyrd-skynyrd",
    "eagles", "boston", "journey", "toto", "santana", "zz-top",
}

SOLO_INCLUDE = re.compile(r"\bsolos?\b", re.IGNORECASE)
SOLO_EXCLUDE = re.compile(
    r"\b(?:bass|drum|drums|percussion|keyboard|keys|piano|organ|synth|vocal|voice|sax|saxophone|violin|cello|flute|trumpet|harmonica|acapella)\b",
    re.IGNORECASE,
)
LEAD_HINT = re.compile(r"\b(?:lead|solo|melody)\b", re.IGNORECASE)
RHYTHM_HINT = re.compile(r"\b(?:rhythm|rhy|backing|acoustic|clean|chord|strumming)\b", re.IGNORECASE)

FORMAT_RANK = {".gp5": 3, ".gp4": 2, ".gp3": 1}


def artist_split_bucket(artist_slug: str) -> int:
    """Deterministic 0..99 bucket from artist slug for artist-level train/val split."""
    h = hashlib.md5(artist_slug.encode("utf-8")).digest()
    return int.from_bytes(h[:4], "big") % 100


def is_a7x(artist_slug: str, path_str: str, title: str = "") -> bool:
    blob = f"{artist_slug} {path_str} {title}".lower()
    return ("avenged" in blob) or ("synyster" in blob) or ("a7x" in blob)


def is_nearby_artist(artist_slug: str) -> bool:
    norm = re.sub(r"[^a-z0-9]+", "-", artist_slug.lower()).strip("-")
    if norm in NEARBY_ARTIST_TOKENS:
        return True
    for tok in NEARBY_ARTIST_TOKENS:
        if len(tok) >= 6 and tok in norm:
            return True
    return False


def _is_valid_guitar(track: gp.Track) -> bool:
    if track.isPercussionTrack or len(track.strings) != 6:
        return False
    prog = track.channel.instrument
    if 24 <= prog <= 31:
        return True
    if re.search(r"\b(?:guitar|gtr|lead|solo|rhythm)\b", track.name or "", re.I) and not (32 <= prog <= 39):
        return True
    return False


def _is_pitched_backing(track: gp.Track) -> bool:
    return (not track.isPercussionTrack) and bool(track.strings)


def _track_window_stats(track: gp.Track, headers: list[gp.MeasureHeader], window: slice) -> dict:
    tuning = {s.number: s.value for s in track.strings}
    measures = track.measures[window]
    h_slice = headers[window]
    total_notes = 0
    non_rest_beats = 0
    single_note_beats = 0
    bends = 0
    expressive = 0
    midi_sum = 0.0
    exact_bars = 0
    bad_frets = 0
    opening_by_string: dict[int, gp.NoteType] = {}

    for h, meas in zip(h_slice, measures):
        beats = next(
            (v.beats for v in meas.voices if any(b.status != gp.BeatStatus.empty for b in v.beats)),
            [],
        )
        dur = sum((b.duration.time for b in beats), Fraction(0))
        if dur == h.length:
            exact_bars += 1
        for beat in beats:
            playable = [n for n in beat.notes if n.type != gp.NoteType.rest and 1 <= n.string <= 6]
            if not playable:
                continue
            non_rest_beats += 1
            if len(playable) == 1:
                single_note_beats += 1
            for n in playable:
                opening_by_string.setdefault(n.string, n.type)
                total_notes += 1
                if n.type == gp.NoteType.normal:
                    if not 0 <= n.value <= 24:
                        bad_frets += 1
                    midi_sum += tuning.get(n.string, 40) + track.offset + n.value
                if n.effect.bend and n.effect.bend.points:
                    bends += 1
                    expressive += 1
                if n.effect.vibrato or beat.effect.vibrato or n.effect.slides or n.effect.hammer:
                    expressive += 1

    n_bars = len(h_slice)
    return {
        "n_bars": n_bars,
        "notes": total_notes,
        "non_rest_beats": non_rest_beats,
        "single_ratio": single_note_beats / max(1, non_rest_beats),
        "mean_midi": midi_sum / max(1, total_notes),
        "bends": bends,
        "expressive": expressive,
        "exact_bar_rate": exact_bars / max(1, n_bars),
        "bad_frets": bad_frets,
        "opening_tie": gp.NoteType.tie in opening_by_string.values(),
    }


def _find_marked_solo_spans(song: gp.Song) -> list[tuple[int, int, str]]:
    markers = [
        (h.number, (h.marker.title or "").strip())
        for h in song.measureHeaders
        if h.marker and (h.marker.title or "").strip()
    ]
    spans: list[tuple[int, int, str]] = []
    n_total = len(song.measureHeaders)
    for idx, (first, title) in enumerate(markers):
        if SOLO_INCLUDE.search(title) and not SOLO_EXCLUDE.search(title):
            last = markers[idx + 1][0] - 1 if idx + 1 < len(markers) else n_total
            length = last - first + 1
            if 4 <= length <= 64:
                spans.append((first, last, title))
    return spans


def _pick_solo_lead_and_backing(
    song: gp.Song,
    first: int,
    last: int,
) -> tuple[gp.Track, list[gp.Track], dict] | None:
    window = slice(first - 1, last)
    headers = song.measureHeaders
    n_bars = last - first + 1

    guitars: list[tuple[gp.Track, dict]] = []
    basses: list[tuple[gp.Track, dict]] = []
    others: list[tuple[gp.Track, dict]] = []

    for tr in song.tracks:
        if not _is_pitched_backing(tr):
            continue
        st = _track_window_stats(tr, headers, window)
        if st["notes"] < 8:
            continue
        role = extract_solos.instrument_role(tr)
        if role == "guitar" and len(tr.strings) == 6:
            guitars.append((tr, st))
        elif role == "bass":
            basses.append((tr, st))
        else:
            others.append((tr, st))

    # Need at least 2 active guitars (lead + rhythm) and 1 active bass
    if len(guitars) < 2 or not basses:
        return None

    def lead_score(tr: gp.Track, st: dict) -> float:
        name = tr.name or ""
        score = 0.0
        if LEAD_HINT.search(name):
            score += 3.0
        if RHYTHM_HINT.search(name) and not LEAD_HINT.search(name):
            score -= 2.5
        # Monophonic, high-register, bend-rich tracks are leads
        score += 3.0 * st["single_ratio"]
        score += (st["mean_midi"] - 55.0) * 0.15
        score += min(3.0, st["bends"] * 0.25)
        score += min(1.5, st["expressive"] * 0.05)
        return score

    ranked = sorted(guitars, key=lambda pair: lead_score(pair[0], pair[1]), reverse=True)
    lead_tr, lead_st = ranked[0]
    rest_guitars = ranked[1:]

    # Strict quality checks on chosen lead track
    if (
        lead_st["notes"] < 16
        or lead_st["notes"] / n_bars < 2.0
        or lead_st["single_ratio"] < 0.65
        or lead_st["exact_bar_rate"] < 0.85
        or lead_st["bad_frets"] > 0
        or lead_st["opening_tie"]
    ):
        return None

    # Require clear lead-vs-rhythm separation (name OR monophonic/register/bend gap)
    best_rhy_tr, best_rhy_st = rest_guitars[0]
    explicit_lead = bool(LEAD_HINT.search(lead_tr.name or "")) and not bool(LEAD_HINT.search(best_rhy_tr.name or ""))
    mono_gap = lead_st["single_ratio"] - best_rhy_st["single_ratio"]
    pitch_gap = lead_st["mean_midi"] - best_rhy_st["mean_midi"]
    bend_edge = lead_st["bends"] >= 3 and lead_st["bends"] >= 2 * max(1, best_rhy_st["bends"])
    if not (explicit_lead or mono_gap >= 0.15 or pitch_gap >= 4.0 or bend_edge):
        return None

    backing_tracks = [tr for tr, _ in rest_guitars] + [tr for tr, _ in basses] + [tr for tr, _ in others]
    return lead_tr, backing_tracks, lead_st


def _is_non_looping_solo(bars: list[list[int]], vocab: guitar_tok.LeadVocab) -> bool:
    """Reject ostinato/repeating-bar loops and single-duration exercises from Stage 2 solos."""
    n = len(bars)
    if n < 4:
        return False
    dur1_id = vocab.stoi["DUR:1"]
    dur_set = set(vocab.dur_ids)
    rest_bars = sum(1 for b in bars if len(b) >= 3 and b[1] == dur1_id and b[2] == vocab.rest_id)
    if rest_bars > max(1, int(0.15 * n)):
        return False
    sigs = [tuple(b) for b in bars]
    if len(set(sigs)) / n < 0.65:
        return False
    frets = {t - vocab.fret_min_id for b in bars for t in b if vocab.fret_min_id <= t <= vocab.fret_max_id}
    durs = {t for b in bars for t in b if t in dur_set}
    if len(frets) < 5 or len(durs) < 2:
        return False
    return True


def _mine_unmarked_solo_spans(
    song: gp.Song,
    covered_bars: set[int],
    vocab: guitar_tok.LeadVocab,
    max_spans: int = 2,
) -> list[tuple[int, int, gp.Track, list[gp.Track], dict]]:
    """Mine high-precision unmarked solo-over-backing spans from full songs."""
    n_bars = len(song.measureHeaders)
    if n_bars < 16:
        return []
    found: list[tuple[int, int, gp.Track, list[gp.Track], dict]] = []
    used = set(covered_bars)
    s_bar = 1
    while s_bar <= n_bars - 7 and len(found) < max_spans:
        e_bar = min(n_bars, s_bar + 15)
        if any(b in used for b in range(s_bar, e_bar + 1)):
            s_bar += 8
            continue
        picked = _pick_solo_lead_and_backing(song, s_bar, e_bar)
        if picked is not None:
            lead_tr, backing_tracks, st = picked
            if (
                st["single_ratio"] >= 0.80
                and st["mean_midi"] >= 63.0
                and (st["bends"] >= 2 or st["expressive"] >= 6)
                and st["exact_bar_rate"] >= 0.90
            ):
                window = slice(s_bar - 1, e_bar)
                sub_track = gp.Track(song, number=lead_tr.number, name=lead_tr.name)
                sub_track.strings = lead_tr.strings
                sub_track.measures = lead_tr.measures[window]
                bars = guitar_tok.encode_lead_bars(sub_track, vocab, max_chord_notes=3)
                if _is_non_looping_solo(bars, vocab):
                    found.append((s_bar, e_bar, lead_tr, backing_tracks, st))
                    used.update(range(s_bar, e_bar + 1))
                    s_bar = e_bar + 1
                    continue
        s_bar += 8
    return found


# Worker-local vocab singleton
_VOCAB: guitar_tok.LeadVocab | None = None


def _get_vocab() -> guitar_tok.LeadVocab:
    global _VOCAB
    if _VOCAB is None:
        torch.set_num_threads(1)
        _VOCAB = guitar_tok.LeadVocab()
    return _VOCAB


def process_song_group(job: tuple[str, str, list[str]]) -> dict:
    """Parse best candidate in a song group and extract Stage 1 tracks + Stage 2 solos."""
    artist_slug, song_key, candidate_paths = job
    vocab = _get_vocab()

    song = None
    chosen_path = None
    parse_errors = 0
    for p_str in candidate_paths:
        try:
            s = gp.parse(p_str)
            if len(s.measureHeaders) >= 8:
                song = s
                chosen_path = p_str
                break
        except Exception:
            parse_errors += 1
            continue

    if song is None or chosen_path is None:
        return {"status": "failed", "parse_errors": parse_errors}

    if is_a7x(artist_slug, chosen_path, song.title or ""):
        return {"status": "excluded_a7x"}

    n_bars = len(song.measureHeaders)
    tempo = int(song.tempo or 120)
    if not (16 <= n_bars <= 400 and 40 <= tempo <= 260):
        return {"status": "filtered_length_or_tempo"}

    nearby = is_nearby_artist(artist_slug)
    bar_ticks_all = [int(h.length) for h in song.measureHeaders]

    # ---------- Stage 1: extract up to 3 distinct valid 6-string guitar tracks ----------
    stage1_items: list[dict] = []
    valid_guitars: list[tuple[gp.Track, dict]] = []
    full_window = slice(0, n_bars)
    for tr in song.tracks:
        if not _is_valid_guitar(tr):
            continue
        st = _track_window_stats(tr, song.measureHeaders, full_window)
        if st["notes"] >= 32 and st["notes"] / n_bars >= 1.0 and st["exact_bar_rate"] >= 0.90 and st["bad_frets"] == 0:
            valid_guitars.append((tr, st))

    # Prefer tracks with more expressive / lead-like variety, deduplicate doubled rhythm tracks
    valid_guitars.sort(key=lambda pair: (pair[1]["single_ratio"], pair[1]["bends"], pair[1]["notes"]), reverse=True)
    seen_hashes: set[bytes] = set()
    for tr, st in valid_guitars:
        if len(stage1_items) >= 3:
            break
        bars = guitar_tok.encode_lead_bars(tr, vocab, max_chord_notes=4)
        flat, offsets = guitar_tok.pack_bars(bars)
        sig = hashlib.md5(bytes(flat.tolist())).digest()
        if sig in seen_hashes:
            continue
        seen_hashes.add(sig)

        chroma_shift = 64 - tr.strings[0].value
        other_tracks = [t for t in song.tracks if t is not tr and _is_pitched_backing(t)]
        if other_tracks:
            bf = guitar_tok.extract_backing_features_from_tracks(
                song.measureHeaders, other_tracks, tempo, chroma_shift=chroma_shift
            )
            has_backing = True
        else:
            bf = guitar_tok.extract_backing_features_from_tracks(
                song.measureHeaders, [], tempo, chroma_shift=chroma_shift
            )
            has_backing = False

        stage1_items.append({
            "artist": artist_slug,
            "song_key": song_key,
            "source": chosen_path,
            "track_name": (tr.name or "").strip(),
            "nearby": nearby,
            "has_backing": has_backing,
            "n_bars": n_bars,
            "bar_feats": bf.to(torch.float16),
            "tokens": flat,
            "bar_offsets": offsets,
            "bar_ticks": torch.tensor(bar_ticks_all, dtype=torch.int32),
        })

    # ---------- Stage 2: auto-mine marked + unmarked solo-over-backing spans ----------
    stage2_items: list[dict] = []
    covered_bars: set[int] = set()

    def _add_stage2(first: int, last: int, section_title: str, lead_tr: gp.Track, backing_tracks: list[gp.Track], lead_st: dict, kind: str) -> None:
        window = slice(first - 1, last)
        try:
            span_tempo, _ = extract_solos.selected_tempo(song, window)
        except Exception:
            span_tempo = tempo
        sub_track = gp.Track(song, number=lead_tr.number, name=lead_tr.name)
        sub_track.strings = lead_tr.strings
        sub_track.measures = lead_tr.measures[window]
        bars = guitar_tok.encode_lead_bars(sub_track, vocab, max_chord_notes=3)
        if not _is_non_looping_solo(bars, vocab):
            return
        flat, offsets = guitar_tok.pack_bars(bars)
        chroma_shift = 64 - lead_tr.strings[0].value
        bf = guitar_tok.extract_backing_features_from_tracks(
            song.measureHeaders, backing_tracks, span_tempo, chroma_shift=chroma_shift, window=window
        )
        stage2_items.append({
            "artist": artist_slug,
            "song_key": song_key,
            "source": chosen_path,
            "section": section_title,
            "kind": kind,
            "first_bar": first,
            "last_bar": last,
            "lead_name": (lead_tr.name or "").strip(),
            "nearby": nearby,
            "n_bars": last - first + 1,
            "notes": lead_st["notes"],
            "bends": lead_st["bends"],
            "single_ratio": round(lead_st["single_ratio"], 3),
            "bar_feats": bf.to(torch.float16),
            "tokens": flat,
            "bar_offsets": offsets,
            "bar_ticks": torch.tensor(bar_ticks_all[window], dtype=torch.int32),
        })
        covered_bars.update(range(first, last + 1))

    for first, last, section_title in _find_marked_solo_spans(song):
        picked = _pick_solo_lead_and_backing(song, first, last)
        if picked is not None:
            lead_tr, backing_tracks, lead_st = picked
            _add_stage2(first, last, section_title, lead_tr, backing_tracks, lead_st, "marked")

    for first, last, lead_tr, backing_tracks, lead_st in _mine_unmarked_solo_spans(song, covered_bars, vocab, max_spans=2):
        _add_stage2(first, last, "Unmarked Solo", lead_tr, backing_tracks, lead_st, "unmarked")

    return {
        "status": "ok",
        "artist": artist_slug,
        "nearby": nearby,
        "stage1": stage1_items,
        "stage2": stage2_items,
    }


def process_chunk(args_tuple: tuple[int, list[tuple[str, str, list[str]]], str]) -> dict:
    """Process a chunk of song groups and write results directly to disk (zero tensor IPC)."""
    chunk_id, chunk_jobs, tmp_dir_str = args_tuple
    tmp_dir = Path(tmp_dir_str)
    s1_train: list[dict] = []
    s1_val: list[dict] = []
    s2_train: list[dict] = []
    s2_val: list[dict] = []
    status_counts: Counter = Counter()
    s2_artists: Counter = Counter()
    s2_nearby = 0

    for job in chunk_jobs:
        res = process_song_group(job)
        status_counts[res["status"]] += 1
        if res["status"] == "ok":
            bucket = artist_split_bucket(res["artist"])
            for it in res["stage1"]:
                (s1_val if bucket < 3 else s1_train).append(it)
            for it in res["stage2"]:
                s2_artists[res["artist"]] += 1
                if it["nearby"]:
                    s2_nearby += 1
                (s2_val if bucket < 5 else s2_train).append(it)

    chunk_path = tmp_dir / f"chunk_{chunk_id:04d}.pt"
    torch.save({"s1_train": s1_train, "s1_val": s1_val, "s2_train": s2_train, "s2_val": s2_val}, chunk_path)
    return {
        "chunk_path": str(chunk_path),
        "n_jobs": len(chunk_jobs),
        "status_counts": dict(status_counts),
        "s1_train_n": len(s1_train),
        "s1_val_n": len(s1_val),
        "s2_train_n": len(s2_train),
        "s2_val_n": len(s2_val),
        "s2_nearby": s2_nearby,
        "s2_artists": dict(s2_artists),
    }


def save_sharded(items: list[dict], out_dir: Path, prefix: str, shard_size: int) -> list[str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: list[str] = []
    if not items:
        return paths
    for idx in range(0, len(items), shard_size):
        shard = items[idx:idx + shard_size]
        fname = f"{prefix}_{idx // shard_size:03d}.pt"
        torch.save(shard, out_dir / fname)
        paths.append(fname)
    return paths


def build_stage3_a7x(
    a7x_dir: Path,
    out_dir: Path,
    holdout_songs: list[str],
    gpn_a7x_dir: Path | None = None,
) -> dict:
    """Pack verified GPO A7X pairs + deduplicated non-holdout GPN A7X solos into Stage 3."""
    vocab = guitar_tok.LeadVocab()
    manifest = json.loads((a7x_dir / "manifest.json").read_text())
    train_items: list[dict] = []
    holdout_items: list[dict] = []

    for row in manifest["spans"]:
        if row.get("status") != "ready":
            continue
        ex_dir = a7x_dir / row["example"]
        backing_song = tabtex.decode((ex_dir / "backing-input.tex").read_text())
        lead_song = tabtex.decode((ex_dir / "lead-target.tex").read_text())
        lead_tr = lead_song.tracks[0]
        lead_tuning = [s.value for s in lead_tr.strings] or list(tabtex.STANDARD_TUNING)
        chroma_shift = 64 - lead_tuning[0]
        bf = guitar_tok.extract_backing_features(backing_song, chroma_shift=chroma_shift)
        bars = guitar_tok.encode_lead_bars(lead_tr, vocab, max_chord_notes=3)
        flat, offsets = guitar_tok.pack_bars(bars)
        song_key = guitar_tok.normalize_song_key(row.get("title", ""), row["source"])

        item = {
            "example": row["example"],
            "artist": "avenged-sevenfold",
            "song_key": song_key,
            "title": row.get("title") or row["example"],
            "source": row["source"],
            "tier": "verified_gpo",
            "first_bar": row["first_bar"],
            "last_bar": row["last_bar"],
            "lead_tuning": lead_tuning,
            "nearby": True,
            "has_backing": True,
            "n_bars": len(bars),
            "bar_feats": bf.to(torch.float16),
            "tokens": flat,
            "bar_offsets": offsets,
            "bar_ticks": torch.tensor([int(h.length) for h in backing_song.measureHeaders], dtype=torch.int32),
        }
        if guitar_tok.matches_holdout(song_key, row["source"], holdout_songs):
            holdout_items.append(item)
        else:
            train_items.append(item)

    existing_train_songs = {it["song_key"] for it in train_items}
    holdout_songs_found = {it["song_key"] for it in holdout_items}
    gpn_added = 0

    if gpn_a7x_dir is not None and gpn_a7x_dir.is_dir():
        # Group GPN files by normalized song key, preferring .gp5 > .gp4 > .gp3 and larger files
        gpn_groups: dict[str, list[tuple[int, int, Path]]] = defaultdict(list)
        for p in sorted(gpn_a7x_dir.glob("*")):
            if not p.is_file() or p.suffix.lower() not in FORMAT_RANK:
                continue
            sk = guitar_tok.normalize_song_key("", p.name)
            if guitar_tok.matches_holdout(sk, p.name, holdout_songs):
                continue
            if sk in existing_train_songs:
                continue
            gpn_groups[sk].append((FORMAT_RANK[p.suffix.lower()], p.stat().st_size, p))

        for sk, cands in sorted(gpn_groups.items()):
            cands.sort(key=lambda x: (x[0], x[1]), reverse=True)
            for _, _, path in cands:
                try:
                    song = gp.parse(str(path))
                except Exception:
                    continue
                real_sk = guitar_tok.normalize_song_key(song.title or "", path.name)
                if guitar_tok.matches_holdout(real_sk, path.name, holdout_songs) or real_sk in existing_train_songs:
                    break
                bar_ticks_all = [int(h.length) for h in song.measureHeaders]
                added_for_song = False
                covered: set[int] = set()

                # Try marked solos first
                for first, last, title in _find_marked_solo_spans(song):
                    picked = _pick_solo_lead_and_backing(song, first, last)
                    if picked is None:
                        continue
                    lead_tr, backing_tracks, st = picked
                    window = slice(first - 1, last)
                    sub_track = gp.Track(song, number=lead_tr.number, name=lead_tr.name)
                    sub_track.strings = lead_tr.strings
                    sub_track.measures = lead_tr.measures[window]
                    bars = guitar_tok.encode_lead_bars(sub_track, vocab, max_chord_notes=3)
                    if not _is_non_looping_solo(bars, vocab):
                        continue
                    try:
                        span_tempo, _ = extract_solos.selected_tempo(song, window)
                    except Exception:
                        span_tempo = int(song.tempo or 120)
                    lead_tuning = [s.value for s in lead_tr.strings]
                    chroma_shift = 64 - lead_tuning[0]
                    bf = guitar_tok.extract_backing_features_from_tracks(
                        song.measureHeaders, backing_tracks, span_tempo, chroma_shift=chroma_shift, window=window
                    )
                    flat, offsets = guitar_tok.pack_bars(bars)
                    train_items.append({
                        "example": f"gpn-{path.stem}-{first}-{last}",
                        "artist": "avenged-sevenfold",
                        "song_key": real_sk,
                        "title": song.title or path.stem,
                        "source": str(path),
                        "tier": "mined_gpn_marked",
                        "first_bar": first,
                        "last_bar": last,
                        "lead_tuning": lead_tuning,
                        "nearby": True,
                        "has_backing": True,
                        "n_bars": len(bars),
                        "bar_feats": bf.to(torch.float16),
                        "tokens": flat,
                        "bar_offsets": offsets,
                        "bar_ticks": torch.tensor(bar_ticks_all[window], dtype=torch.int32),
                    })
                    covered.update(range(first, last + 1))
                    gpn_added += 1
                    added_for_song = True

                # If no marked solo, try unmarked high-confidence solos
                if not added_for_song:
                    for first, last, lead_tr, backing_tracks, st in _mine_unmarked_solo_spans(song, covered, vocab, max_spans=1):
                        window = slice(first - 1, last)
                        sub_track = gp.Track(song, number=lead_tr.number, name=lead_tr.name)
                        sub_track.strings = lead_tr.strings
                        sub_track.measures = lead_tr.measures[window]
                        bars = guitar_tok.encode_lead_bars(sub_track, vocab, max_chord_notes=3)
                        try:
                            span_tempo, _ = extract_solos.selected_tempo(song, window)
                        except Exception:
                            span_tempo = int(song.tempo or 120)
                        lead_tuning = [s.value for s in lead_tr.strings]
                        chroma_shift = 64 - lead_tuning[0]
                        bf = guitar_tok.extract_backing_features_from_tracks(
                            song.measureHeaders, backing_tracks, span_tempo, chroma_shift=chroma_shift, window=window
                        )
                        flat, offsets = guitar_tok.pack_bars(bars)
                        train_items.append({
                            "example": f"gpn-{path.stem}-{first}-{last}",
                            "artist": "avenged-sevenfold",
                            "song_key": real_sk,
                            "title": song.title or path.stem,
                            "source": str(path),
                            "tier": "mined_gpn_unmarked",
                            "first_bar": first,
                            "last_bar": last,
                            "lead_tuning": lead_tuning,
                            "nearby": True,
                            "has_backing": True,
                            "n_bars": len(bars),
                            "bar_feats": bf.to(torch.float16),
                            "tokens": flat,
                            "bar_offsets": offsets,
                            "bar_ticks": torch.tensor(bar_ticks_all[window], dtype=torch.int32),
                        })
                        gpn_added += 1
                        added_for_song = True

                if added_for_song:
                    existing_train_songs.add(real_sk)
                    break

    train_songs = {it["song_key"] for it in train_items}
    assert not (train_songs & holdout_songs_found), f"A7X leakage: {train_songs & holdout_songs_found}"

    s3_dir = out_dir / "stage3"
    s3_dir.mkdir(parents=True, exist_ok=True)
    torch.save(train_items, s3_dir / "train_000.pt")
    torch.save(holdout_items, s3_dir / "holdout_000.pt")
    return {
        "train_pairs": len(train_items),
        "gpn_added_pairs": gpn_added,
        "train_songs": sorted(train_songs),
        "train_bars": sum(it["n_bars"] for it in train_items),
        "holdout_pairs": [it["example"] for it in holdout_items],
        "holdout_songs": sorted(holdout_songs_found),
        "holdout_bars": sum(it["n_bars"] for it in holdout_items),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("raw_gpo", type=Path, help="Folder of raw GP3/GP4/GP5 tabs organized by artist")
    ap.add_argument("a7x_marked", type=Path, help="Folder of verified target-artist solo pairs")
    ap.add_argument("out", type=Path, help="Output corpus directory")
    ap.add_argument("--gpn-a7x", type=Path, default=None, help="Optional extra target-artist raw folder")
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--shard-size-s1", type=int, default=800)
    ap.add_argument("--shard-size-s2", type=int, default=500)
    ap.add_argument("--limit-groups", type=int, default=0, help="Debug limit on song groups")
    args = ap.parse_args()

    t0 = time.time()
    print(f"Scanning {args.raw_gpo}...", flush=True)

    # 1. Discover all GP3/GP4/GP5 files, exclude A7X, dedupe exact sha256, group by (artist, song_key)
    seen_sha: set[str] = set()
    groups: dict[tuple[str, str], list[tuple[int, int, str]]] = defaultdict(list)
    total_files = 0
    excluded_a7x_files = 0
    exact_dupes = 0

    for path in sorted(args.raw_gpo.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in FORMAT_RANK:
            continue
        total_files += 1
        rel = path.relative_to(args.raw_gpo)
        artist_slug = rel.parts[0].lower() if len(rel.parts) > 1 else "unknown"
        if is_a7x(artist_slug, str(rel)):
            excluded_a7x_files += 1
            continue
        data = path.read_bytes()
        sha = hashlib.sha256(data).hexdigest()
        if sha in seen_sha:
            exact_dupes += 1
            continue
        seen_sha.add(sha)
        song_key = guitar_tok.normalize_song_key("", path.name)
        rank = FORMAT_RANK[path.suffix.lower()]
        groups[(artist_slug, song_key)].append((rank, len(data), str(path)))

    jobs: list[tuple[str, str, list[str]]] = []
    for (artist_slug, song_key), cands in sorted(groups.items()):
        cands.sort(key=lambda x: (x[0], x[1]), reverse=True)
        jobs.append((artist_slug, song_key, [p for _, _, p in cands]))

    if args.limit_groups > 0:
        jobs = jobs[:args.limit_groups]

    print(
        f"Discovered {total_files} files -> excluded {excluded_a7x_files} A7X, "
        f"dropped {exact_dupes} exact sha256 dupes -> {len(jobs)} unique (artist, song) groups "
        f"in {time.time() - t0:.1f}s",
        flush=True,
    )

    # 2. Parallel parse + extract Stage 1 & Stage 2 in chunks (zero tensor IPC across pipes)
    tmp_dir = args.out / "_tmp_chunks"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    chunk_size = 250
    chunk_tasks = [
        (cid, jobs[i:i + chunk_size], str(tmp_dir))
        for cid, i in enumerate(range(0, len(jobs), chunk_size))
    ]

    status_counts: Counter = Counter()
    s2_artists: Counter = Counter()
    s2_nearby_count = 0
    chunk_paths: list[Path] = []
    done_jobs = 0
    tot_s1 = 0
    tot_s2 = 0

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(process_chunk, task) for task in chunk_tasks]
        for fut in as_completed(futures):
            res = fut.result()
            done_jobs += res["n_jobs"]
            chunk_paths.append(Path(res["chunk_path"]))
            status_counts.update(res["status_counts"])
            s2_artists.update(res["s2_artists"])
            s2_nearby_count += res["s2_nearby"]
            tot_s1 += res["s1_train_n"] + res["s1_val_n"]
            tot_s2 += res["s2_train_n"] + res["s2_val_n"]
            if done_jobs % 1500 < chunk_size or done_jobs == len(jobs):
                print(
                    f"  processed {done_jobs}/{len(jobs)} groups ({time.time() - t0:.1f}s)  "
                    f"stage1_tracks={tot_s1}  stage2_solos={tot_s2}",
                    flush=True,
                )

    # 3. Merge chunks into cleanly sized shards and remove temp chunks
    s1_train, s1_val, s2_train, s2_val = [], [], [], []
    for cp in sorted(chunk_paths):
        d = torch.load(cp, map_location="cpu", weights_only=False)
        s1_train.extend(d["s1_train"])
        s1_val.extend(d["s1_val"])
        s2_train.extend(d["s2_train"])
        s2_val.extend(d["s2_val"])
        cp.unlink()
    try:
        tmp_dir.rmdir()
    except OSError:
        pass

    args.out.mkdir(parents=True, exist_ok=True)
    s1_train_shards = save_sharded(s1_train, args.out / "stage1", "train", args.shard_size_s1)
    s1_val_shards = save_sharded(s1_val, args.out / "stage1", "val", args.shard_size_s1)
    s2_train_shards = save_sharded(s2_train, args.out / "stage2", "train", args.shard_size_s2)
    s2_val_shards = save_sharded(s2_val, args.out / "stage2", "val", args.shard_size_s2)

    s3_stats = build_stage3_a7x(args.a7x_marked, args.out, FIXED_A7X_HOLDOUT, gpn_a7x_dir=args.gpn_a7x)

    vocab = guitar_tok.LeadVocab()
    summary = {
        "vocab_size": len(vocab),
        "elapsed_s": round(time.time() - t0, 1),
        "raw_scan": {
            "total_files": total_files,
            "excluded_a7x_files": excluded_a7x_files,
            "exact_sha256_dupes": exact_dupes,
            "unique_song_groups": len(jobs),
            "status_counts": dict(status_counts),
        },
        "stage1": {
            "train_tracks": len(s1_train),
            "val_tracks": len(s1_val),
            "train_bars": sum(it["n_bars"] for it in s1_train),
            "val_bars": sum(it["n_bars"] for it in s1_val),
            "train_tokens": sum(len(it["tokens"]) for it in s1_train),
            "val_tokens": sum(len(it["tokens"]) for it in s1_val),
            "tracks_with_backing": sum(1 for it in s1_train + s1_val if it["has_backing"]),
            "train_shards": s1_train_shards,
            "val_shards": s1_val_shards,
        },
        "stage2": {
            "train_solos": len(s2_train),
            "val_solos": len(s2_val),
            "nearby_style_solos": s2_nearby_count,
            "train_bars": sum(it["n_bars"] for it in s2_train),
            "val_bars": sum(it["n_bars"] for it in s2_val),
            "train_tokens": sum(len(it["tokens"]) for it in s2_train),
            "val_tokens": sum(len(it["tokens"]) for it in s2_val),
            "unique_artists": len(s2_artists),
            "top_artists": s2_artists.most_common(25),
            "train_shards": s2_train_shards,
            "val_shards": s2_val_shards,
        },
        "stage3": s3_stats,
    }
    (args.out / "corpus_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("\n=== CORPUS SUMMARY ===")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
