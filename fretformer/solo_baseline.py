#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = ["PyGuitarPro>=0.9", "torch>=2.0"]
# ///
"""Bar-conditioned notation-only guitar solo baseline and song-level holdout runner.

Trains a compact autoregressive Transformer on verified (backing, lead) tab pairs
from `extract_solos.py`, strictly holding out an entire song (and any alternate
versions), then generates a lead track from the held-out backing alone, runs
conditioning ablations and playability checks, and exports a combined listening
GP5 containing the generated lead alongside the original backing tracks.

Example:
    uv run fretformer/solo_baseline.py holdout \
      data/curated-solos \
      outputs/holdout-seize-the-day \
      --holdout seize-the-day
"""

from __future__ import annotations

import argparse
from collections import Counter
from copy import copy
from dataclasses import dataclass
from fractions import Fraction
from io import BytesIO
import json
import math
from pathlib import Path
import random
import re
import sys
import time

import guitarpro as gp
import torch
import torch.nn as nn
import torch.nn.functional as F

if __package__:
    from . import extract_solos, tabtex
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import extract_solos
    import tabtex


# ---------------------------------------------------------------- song identity

ALIASES = {
    "missing-in-action": "mia",
    "m-i-a": "mia",
}


def normalize_song_key(title: str, source: str) -> str:
    """Canonical song identifier used to prevent song-level leakage across versions."""
    stem = Path(source).stem.lower()
    stem = re.sub(r"-\d+$", "", stem)  # strip trailing GPO tab ID
    stem = re.sub(r"-(?:v\d+|\d+)$", "", stem)  # strip version suffix
    raw = (title or "").strip().lower()
    if raw:
        key = re.sub(r"[^a-z0-9]+", "-", raw).strip("-")
    else:
        key = re.sub(r"[^a-z0-9]+", "-", stem).strip("-")
    return ALIASES.get(key, key)


def matches_holdout(song_key: str, source: str, holdout_terms: list[str]) -> bool:
    stem = re.sub(r"[^a-z0-9]+", "-", Path(source).stem.lower()).strip("-")
    for term in holdout_terms:
        norm = ALIASES.get(re.sub(r"[^a-z0-9]+", "-", term.lower()).strip("-"),
                           re.sub(r"[^a-z0-9]+", "-", term.lower()).strip("-"))
        if norm and (norm == song_key or norm in song_key or norm in stem):
            return True
    return False


# ---------------------------------------------------------------- duration & bends

# Standard durations supported in GP5 (value, isDotted, tuplet_enters)
CANONICAL_DURATIONS: list[tuple[int, bool, int]] = [
    (1, False, 1),
    (1, True, 1),
    (2, False, 1),
    (2, True, 1),
    (4, False, 1),
    (4, True, 1),
    (4, False, 3),
    (8, False, 1),
    (8, True, 1),
    (8, False, 3),
    (16, False, 1),
    (16, True, 1),
    (16, False, 3),
    (16, False, 5),
    (16, False, 6),
    (16, False, 7),
    (32, False, 1),
    (32, True, 1),
    (32, False, 3),
    (32, False, 6),
    (64, False, 1),
]


def duration_token(val: int, dotted: bool, tup: int) -> str:
    tok = f"DUR:{val}"
    if dotted:
        tok += ":d"
    if tup != 1:
        tok += f":tu{tup}"
    return tok


def parse_duration_token(tok: str) -> tuple[int, bool, int]:
    parts = tok.split(":")
    val = int(parts[1])
    dotted = "d" in parts[2:]
    tup = 1
    for p in parts[2:]:
        if p.startswith("tu"):
            tup = int(p[2:])
    return val, dotted, tup


def duration_ticks(val: int, dotted: bool, tup: int) -> Fraction:
    base = Fraction(3840, val)
    if dotted:
        base = base * Fraction(3, 2)
    if tup != 1:
        times = tabtex.TUPLETS.get(tup) or (1 << (tup.bit_length() - 1))
        base = base * Fraction(times, tup)
    return base


# Canonical bend archetypes -> tabtex bend points (position 0..12, value in quarter-tones)
BEND_SHAPES: dict[str, str] = {
    "BE:half": "be (0 0 6 2 12 2)",
    "BE:full": "be (0 0 4 4 12 4)",
    "BE:1.5": "be (0 0 4 6 12 6)",
    "BE:2.0": "be (0 0 4 8 12 8)",
    "BE:half_rel": "be (0 0 4 2 8 2 12 0)",
    "BE:full_rel": "be (0 0 4 4 8 4 12 0)",
    "BE:1.5_rel": "be (0 0 4 6 8 6 12 0)",
    "BE:pre_half": "be (0 2 12 2)",
    "BE:pre_full": "be (0 4 12 4)",
    "BE:pre_half_rel": "be (0 2 6 2 12 0)",
    "BE:pre_full_rel": "be (0 4 6 4 12 0)",
}


def classify_bend(bend: gp.BendEffect) -> str:
    pts = bend.points
    start_v = pts[0].value
    peak_v = max(p.value for p in pts)
    end_v = pts[-1].value
    if peak_v <= 2:
        step = "half"
    elif peak_v <= 4:
        step = "full"
    elif peak_v <= 6:
        step = "1.5"
    else:
        step = "2.0"
    pre = start_v >= 2
    rel = end_v < peak_v - 1
    if pre:
        base = "half" if step == "half" else "full"
        return f"BE:pre_{base}_rel" if rel else f"BE:pre_{base}"
    if rel and step in ("half", "full", "1.5"):
        return f"BE:{step}_rel"
    return f"BE:{step}"


EFFECT_TOKENS = [
    "FX:v", "FX:h", "FX:pm", "FX:st", "FX:lr", "FX:g",
    "FX:sl", "FX:ss", "FX:sib", "FX:sia", "FX:sou", "FX:sod",
    "FX:nh", "FX:ah", "FX:ph", "FX:tp16", "FX:tp32",
    *sorted(BEND_SHAPES.keys()),
]


# ---------------------------------------------------------------- vocabulary

class LeadVocab:
    """Compact structured guitar-tab vocabulary aligned 1:1 with `tabtex`."""

    SPECIAL = ["<PAD>", "<BOS>", "<EOS>", "<BAR>", "<EOB>", "REST"]

    def __init__(self) -> None:
        tokens = list(self.SPECIAL)
        tokens += [duration_token(v, d, t) for v, d, t in CANONICAL_DURATIONS]
        tokens += [f"STR:{s}" for s in range(1, 7)]
        tokens += [f"FRET:{f}" for f in range(0, 25)]
        tokens += ["FRET:TIE", "FRET:DEAD"]
        tokens += EFFECT_TOKENS
        self.itos = tokens
        self.stoi = {tok: i for i, tok in enumerate(tokens)}

        self.pad_id = self.stoi["<PAD>"]
        self.bos_id = self.stoi["<BOS>"]
        self.eos_id = self.stoi["<EOS>"]
        self.bar_id = self.stoi["<BAR>"]
        self.eob_id = self.stoi["<EOB>"]
        self.rest_id = self.stoi["REST"]

        self.dur_ids = [self.stoi[t] for t in tokens if t.startswith("DUR:")]
        self.str_ids = [self.stoi[f"STR:{s}"] for s in range(1, 7)]
        self.fret_num_ids = [self.stoi[f"FRET:{f}"] for f in range(0, 25)]
        self.tie_id = self.stoi["FRET:TIE"]
        self.dead_id = self.stoi["FRET:DEAD"]
        self.fret_all_ids = [*self.fret_num_ids, self.tie_id, self.dead_id]
        self.fx_ids = [self.stoi[t] for t in EFFECT_TOKENS]
        self.bend_ids = {self.stoi[t] for t in BEND_SHAPES}
        self.slide_ids = {self.stoi[f"FX:{s}"] for s in ("sl", "ss", "sib", "sia", "sou", "sod")}
        self.dur_ticks_by_id = {
            tid: duration_ticks(*parse_duration_token(self.itos[tid]))
            for tid in self.dur_ids
        }

    def __len__(self) -> int:
        return len(self.itos)

    def transpose_token(self, tid: int, semitones: int) -> int:
        tok = self.itos[tid]
        if tok.startswith("FRET:") and tok[5:].isdigit():
            fret = int(tok[5:]) + semitones
            if not 0 <= fret <= 24:
                raise ValueError(f"transposed fret {fret} out of [0, 24]")
            return self.stoi[f"FRET:{fret}"]
        return tid


# ---------------------------------------------------------------- tokenize / detokenize

def extract_note_fx(beat: gp.Beat, note: gp.Note) -> list[str]:
    fx: list[str] = []
    e, n = beat.effect, note.effect
    if n.vibrato or e.vibrato:
        fx.append("FX:v")
    if n.hammer:
        fx.append("FX:h")
    if n.palmMute:
        fx.append("FX:pm")
    if n.staccato:
        fx.append("FX:st")
    if n.letRing:
        fx.append("FX:lr")
    if n.ghostNote:
        fx.append("FX:g")
    for s in n.slides:
        if s in tabtex.SLIDES:
            fx.append(f"FX:{tabtex.SLIDES[s]}")
            break
    if n.harmonic is not None:
        for tag, cls in (("nh", gp.NaturalHarmonic), ("ah", gp.ArtificialHarmonic), ("ph", gp.PinchHarmonic)):
            if isinstance(n.harmonic, cls):
                fx.append(f"FX:{tag}")
                break
    if n.tremoloPicking is not None:
        spd = n.tremoloPicking.duration.value
        fx.append("FX:tp32" if spd == 32 else "FX:tp16")
    if n.bend is not None and n.bend.points:
        fx.append(classify_bend(n.bend))
    return fx


def encode_lead_bars(track: gp.Track, vocab: LeadVocab) -> list[list[int]]:
    """Convert a lead Guitar Pro track into per-bar token-ID sequences."""
    bars: list[list[int]] = []
    for measure in track.measures:
        toks = [vocab.bar_id]
        beats = next(
            (v.beats for v in measure.voices if any(b.status != gp.BeatStatus.empty for b in v.beats)),
            [],
        )
        if not beats:
            toks += [vocab.stoi[duration_token(1, False, 1)], vocab.rest_id, vocab.eob_id]
            bars.append(toks)
            continue

        for beat in beats:
            d = beat.duration
            dtok = duration_token(d.value, d.isDotted, d.tuplet.enters)
            if dtok not in vocab.stoi:
                # Fallback to nearest standard duration without exotic tuplet
                dtok = duration_token(d.value, d.isDotted, 1)
            toks.append(vocab.stoi[dtok])
            playable = [n for n in beat.notes if n.type != gp.NoteType.rest and 1 <= n.string <= 6]
            if not playable:
                toks.append(vocab.rest_id)
                continue
            # Sort strings ascending for canonical order, cap at 3 simultaneous notes
            seen_s = set()
            for note in sorted(playable, key=lambda n: n.string):
                if note.string in seen_s or len(seen_s) >= 3:
                    continue
                seen_s.add(note.string)
                toks.append(vocab.stoi[f"STR:{note.string}"])
                if note.type == gp.NoteType.tie:
                    toks.append(vocab.tie_id)
                elif note.type == gp.NoteType.dead:
                    toks.append(vocab.dead_id)
                else:
                    fret = max(0, min(24, int(note.value)))
                    toks.append(vocab.stoi[f"FRET:{fret}"])
                for ftok in extract_note_fx(beat, note):
                    if ftok in vocab.stoi:
                        toks.append(vocab.stoi[ftok])
        toks.append(vocab.eob_id)
        bars.append(toks)
    return bars


def tokens_to_tabtex_measures(
    bars: list[list[int]],
    vocab: LeadVocab,
    prefixes: list[list[str]],
) -> tuple[str, dict]:
    """Convert per-bar token IDs into a tabtex track body + syntax diagnostics."""
    measure_strs: list[str] = []
    syntax_issues = 0
    cur_dur: int | None = None

    for bar_idx, bar_toks in enumerate(bars):
        prefix = list(prefixes[bar_idx]) if bar_idx < len(prefixes) else []
        items: list[tuple[int, str]] = []
        i = 0
        # Skip optional leading <BAR>
        if i < len(bar_toks) and bar_toks[i] == vocab.bar_id:
            i += 1
        while i < len(bar_toks):
            tid = bar_toks[i]
            if tid in (vocab.eob_id, vocab.eos_id, vocab.pad_id):
                break
            tok = vocab.itos[tid]
            if not tok.startswith("DUR:"):
                syntax_issues += 1
                i += 1
                continue
            val, dotted, tup = parse_duration_token(tok)
            i += 1
            if i >= len(bar_toks):
                syntax_issues += 1
                break
            if bar_toks[i] == vocab.rest_id:
                i += 1
                tags = []
                if dotted:
                    tags.append("d")
                if tup != 1:
                    tags.append(f"tu {tup}")
                tag_str = "{" + " ".join(tags) + "}" if tags else ""
                items.append((val, f"r{tag_str}"))
                continue

            notes: list[str] = []
            while i < len(bar_toks) and vocab.itos[bar_toks[i]].startswith("STR:"):
                s_num = int(vocab.itos[bar_toks[i]].split(":")[1])
                i += 1
                if i >= len(bar_toks) or not vocab.itos[bar_toks[i]].startswith("FRET:"):
                    syntax_issues += 1
                    break
                f_raw = vocab.itos[bar_toks[i]].split(":")[1]
                i += 1
                head = "-" if f_raw == "TIE" else ("x" if f_raw == "DEAD" else f_raw)
                tags: list[str] = []
                if dotted:
                    tags.append("d")
                if tup != 1:
                    tags.append(f"tu {tup}")
                while i < len(bar_toks) and (
                    vocab.itos[bar_toks[i]].startswith("FX:")
                    or vocab.itos[bar_toks[i]].startswith("BE:")
                ):
                    ftok = vocab.itos[bar_toks[i]]
                    i += 1
                    if ftok in BEND_SHAPES:
                        tags.append(BEND_SHAPES[ftok])
                    elif ftok == "FX:tp16":
                        tags.append("tp 16")
                    elif ftok == "FX:tp32":
                        tags.append("tp 32")
                    elif ftok.startswith("FX:"):
                        tags.append(ftok[3:])
                tag_str = "{" + " ".join(tags) + "}" if tags else ""
                notes.append(f"{head}.{s_num}{tag_str}")

            if not notes:
                syntax_issues += 1
                continue
            if len(notes) == 1:
                items.append((val, notes[0]))
            else:
                items.append((val, "(" + " ".join(notes) + ")"))

        if not items:
            items = [(1, "r")]
            syntax_issues += 1
        parts = list(prefix)
        if items[0][0] != cur_dur:
            cur_dur = items[0][0]
            parts.append(f":{cur_dur}")
        parts.extend(s if v == cur_dur else f"{s}.{v}" for v, s in items)
        measure_strs.append(" ".join(parts))

    return " | \n".join(measure_strs), {"syntax_issues": syntax_issues}


def build_lead_tex(
    backing_song: gp.Song,
    bars: list[list[int]],
    vocab: LeadVocab,
    track_name: str = "Generated Lead",
    instrument: int = 30,
    tuning: list[int] | None = None,
) -> tuple[str, dict]:
    """Build a standalone `tabtex` document for a generated lead aligned to `backing_song`."""
    if tuning is None:
        tuning = infer_lead_tuning(backing_song)
    prefixes = tabtex._measure_prefixes(backing_song)
    tuning_str = " ".join(f"{tabtex.NOTES[v % 12]}{v // 12}" for v in tuning)
    lines = [f'\\title "{tabtex._clean(backing_song.title)}"']
    if tabtex._clean(backing_song.artist):
        lines.append(f'\\artist "{tabtex._clean(backing_song.artist)}"')
    lines += [
        f"\\tempo {backing_song.tempo}",
        ".",
        f'\\track "{tabtex._clean(track_name)}"',
        f"\\instrument {instrument}",
        f"\\tuning {tuning_str}",
        "\\frets 24",
    ]
    body, diag = tokens_to_tabtex_measures(bars, vocab, prefixes)
    lines.append(body)
    return "\n".join(lines) + "\n", diag


def infer_lead_tuning(backing_song: gp.Song) -> list[int]:
    """Infer a 6-string lead tuning compatible with the backing electric guitars."""
    six_string = [
        tuple(s.value for s in tr.strings)
        for tr in backing_song.tracks
        if len(tr.strings) == 6 and not tr.isPercussionTrack and 24 <= tr.channel.instrument <= 31
    ]
    if six_string:
        # Prefer distorted/overdriven electric guitar tuning if present, else most common
        electric = [
            tuple(s.value for s in tr.strings)
            for tr in backing_song.tracks
            if len(tr.strings) == 6 and not tr.isPercussionTrack and 29 <= tr.channel.instrument <= 30
        ]
        pool = electric or six_string
        return list(Counter(pool).most_common(1)[0][0])
    return list(tabtex.STANDARD_TUNING)


# ---------------------------------------------------------------- backing features

BACKING_SLOTS = 4
SLOT_FEAT_DIM = 12 + 12 + 3  # backing chroma + bass chroma + (onset_density, register, coverage)
BAR_FEAT_DIM = BACKING_SLOTS * SLOT_FEAT_DIM + 12 + 12 + 2 + 6  # 140


def extract_backing_features(backing_song: gp.Song, chroma_shift: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute tuning-aware, bar-aligned harmonic & rhythmic features from backing tracks.

    `chroma_shift` shifts pitch classes into the reference E-standard string-1 frame
    so songs tuned down (e.g. Drop C#) align pitch-class-for-pitch-class with Drop D / E std.

    Returns:
        bar_feats:  [n_bars, BAR_FEAT_DIM]
        slot_feats: [n_bars, BACKING_SLOTS, SLOT_FEAT_DIM]
    """
    n_bars = len(backing_song.measureHeaders)
    slot_chroma = torch.zeros(n_bars, BACKING_SLOTS, 12)
    slot_bass = torch.zeros(n_bars, BACKING_SLOTS, 12)
    slot_onsets = torch.zeros(n_bars, BACKING_SLOTS)
    slot_pitch_sum = torch.zeros(n_bars, BACKING_SLOTS)
    slot_pitch_wt = torch.zeros(n_bars, BACKING_SLOTS)
    slot_active = torch.zeros(n_bars, BACKING_SLOTS)

    for tr in backing_song.tracks:
        if tr.isPercussionTrack or not tr.strings:
            continue
        tuning = {s.number: s.value for s in tr.strings}
        is_bass = (32 <= tr.channel.instrument <= 39) or len(tr.strings) <= 5
        for bi, (header, meas) in enumerate(zip(backing_song.measureHeaders, tr.measures)):
            bar_len = float(header.length) or 3840.0
            beats = next(
                (v.beats for v in meas.voices if any(b.status != gp.BeatStatus.empty for b in v.beats)),
                [],
            )
            cursor = 0.0
            for beat in beats:
                dur = float(beat.duration.time)
                s0 = max(0, min(BACKING_SLOTS - 1, int(BACKING_SLOTS * cursor / bar_len)))
                s1 = max(s0, min(BACKING_SLOTS - 1, int(BACKING_SLOTS * max(cursor, cursor + dur - 1e-3) / bar_len)))
                pitched = [n for n in beat.notes if n.type in (gp.NoteType.normal, gp.NoteType.tie)]
                if pitched:
                    slot_onsets[bi, s0] += 1.0
                    for sl in range(s0, s1 + 1):
                        slot_active[bi, sl] += 1.0
                        for note in pitched:
                            midi = tuning.get(note.string, 40) + tr.offset + note.value
                            pc = (midi + chroma_shift) % 12
                            wt = dur / (s1 - s0 + 1)
                            slot_chroma[bi, sl, pc] += wt
                            if is_bass:
                                slot_bass[bi, sl, pc] += wt
                            else:
                                slot_pitch_sum[bi, sl] += midi * wt
                                slot_pitch_wt[bi, sl] += wt
                cursor += dur

    # Normalize chroma histograms per slot and per bar
    bar_chroma = slot_chroma.sum(dim=1)
    bar_bass = slot_bass.sum(dim=1)
    bar_chroma = bar_chroma / bar_chroma.sum(dim=-1, keepdim=True).clamp(min=1e-6)
    bar_bass = bar_bass / bar_bass.sum(dim=-1, keepdim=True).clamp(min=1e-6)

    slot_chroma_n = slot_chroma / slot_chroma.sum(dim=-1, keepdim=True).clamp(min=1e-6)
    slot_bass_n = slot_bass / slot_bass.sum(dim=-1, keepdim=True).clamp(min=1e-6)

    # Fall back to bar-level bass/chroma for empty slots so harmony stays defined
    empty_c = slot_chroma.sum(dim=-1, keepdim=True) < 1e-6
    empty_b = slot_bass.sum(dim=-1, keepdim=True) < 1e-6
    slot_chroma_n = torch.where(empty_c, bar_chroma.unsqueeze(1).expand_as(slot_chroma_n), slot_chroma_n)
    slot_bass_n = torch.where(empty_b, bar_bass.unsqueeze(1).expand_as(slot_bass_n), slot_bass_n)

    mean_pitch = torch.where(
        slot_pitch_wt > 0,
        (slot_pitch_sum / slot_pitch_wt.clamp(min=1e-6) - 55.0) / 15.0,
        torch.zeros_like(slot_pitch_wt),
    )
    onset_feat = torch.log1p(slot_onsets) / 3.0
    active_feat = (slot_active > 0).float()

    slot_feats = torch.cat(
        [slot_chroma_n, slot_bass_n, onset_feat.unsqueeze(-1), mean_pitch.unsqueeze(-1), active_feat.unsqueeze(-1)],
        dim=-1,
    )

    # Harmonic transitions (prev bar & next bar L1 chroma difference)
    prev_diff = torch.zeros(n_bars, 1)
    next_diff = torch.zeros(n_bars, 1)
    if n_bars > 1:
        diff = (bar_chroma[1:] - bar_chroma[:-1]).abs().sum(dim=-1, keepdim=True) * 0.5
        prev_diff[1:] = diff
        next_diff[:-1] = diff

    # Global / per-bar tempo, meter, relative solo position
    tempo = float(backing_song.tempo or 120)
    bar_globals = torch.zeros(n_bars, 6)
    for bi, h in enumerate(backing_song.measureHeaders):
        bar_globals[bi, 0] = math.log(max(tempo, 30.0) / 120.0)
        bar_globals[bi, 1] = h.timeSignature.numerator / 4.0
        bar_globals[bi, 2] = h.timeSignature.denominator.value / 4.0
        bar_globals[bi, 3] = bi / max(1, n_bars - 1)
        bar_globals[bi, 4] = 1.0 if bi == 0 else 0.0
        bar_globals[bi, 5] = 1.0 if bi == n_bars - 1 else 0.0

    bar_feats = torch.cat(
        [slot_feats.reshape(n_bars, -1), bar_chroma, bar_bass, prev_diff, next_diff, bar_globals],
        dim=-1,
    )
    return bar_feats, slot_feats


def transpose_backing_features(
    bar_feats: torch.Tensor,
    slot_feats: torch.Tensor,
    semitones: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Circularly shift all 12-dim chroma & bass-chroma slices by `semitones`."""
    if semitones % 12 == 0:
        return bar_feats, slot_feats
    shift = semitones % 12
    sf = slot_feats.clone()
    sf[..., :12] = torch.roll(sf[..., :12], shifts=shift, dims=-1)
    sf[..., 12:24] = torch.roll(sf[..., 12:24], shifts=shift, dims=-1)
    bf = bar_feats.clone()
    n_slot_flat = BACKING_SLOTS * SLOT_FEAT_DIM
    bf[..., :n_slot_flat] = sf.reshape(bf.shape[0], n_slot_flat)
    bf[..., n_slot_flat:n_slot_flat + 12] = torch.roll(bf[..., n_slot_flat:n_slot_flat + 12], shifts=shift, dims=-1)
    bf[..., n_slot_flat + 12:n_slot_flat + 24] = torch.roll(
        bf[..., n_slot_flat + 12:n_slot_flat + 24], shifts=shift, dims=-1
    )
    return bf, sf


# ---------------------------------------------------------------- dataset

@dataclass
class SoloPair:
    example: str
    song_key: str
    title: str
    source: str
    first_bar: int
    last_bar: int
    backing_tex_path: Path
    backing_gp5_path: Path
    lead_tex_path: Path
    lead_gp5_path: Path
    bar_feats: torch.Tensor        # [n_bars, BAR_FEAT_DIM]
    slot_feats: torch.Tensor       # [n_bars, BACKING_SLOTS, SLOT_FEAT_DIM]
    lead_bars: list[list[int]]     # len = n_bars
    bar_lengths: list[Fraction]    # exact ticks per bar
    lead_tuning: list[int]
    chroma_shift: int


def load_dataset(dataset_dir: Path, vocab: LeadVocab) -> list[SoloPair]:
    manifest = json.loads((dataset_dir / "manifest.json").read_text())
    pairs: list[SoloPair] = []
    for row in manifest["spans"]:
        if row.get("status") != "ready":
            continue
        ex_dir = dataset_dir / row["example"]
        backing_tex = ex_dir / "backing-input.tex"
        backing_gp5 = ex_dir / "backing-input.gp5"
        lead_tex = ex_dir / "lead-target.tex"
        lead_gp5 = ex_dir / "lead-target.gp5"

        # Decode from tabtex (verifying text-only input path)
        backing_song = tabtex.decode(backing_tex.read_text())
        lead_song = tabtex.decode(lead_tex.read_text())
        lead_track = lead_song.tracks[0]
        lead_tuning = [s.value for s in lead_track.strings] or list(tabtex.STANDARD_TUNING)
        # Shift chroma so string 1 open = E5 (64) across all tunings (Drop D, E std, Drop C#)
        chroma_shift = 64 - lead_tuning[0]

        bar_feats, slot_feats = extract_backing_features(backing_song, chroma_shift=chroma_shift)
        lead_bars = encode_lead_bars(lead_track, vocab)
        bar_lengths = [Fraction(h.length) for h in backing_song.measureHeaders]
        assert len(lead_bars) == len(bar_lengths) == bar_feats.shape[0], (
            f"bar count mismatch in {row['example']}"
        )

        pairs.append(
            SoloPair(
                example=row["example"],
                song_key=normalize_song_key(row.get("title", ""), row["source"]),
                title=row.get("title") or row["example"],
                source=row["source"],
                first_bar=row["first_bar"],
                last_bar=row["last_bar"],
                backing_tex_path=backing_tex,
                backing_gp5_path=backing_gp5,
                lead_tex_path=lead_tex,
                lead_gp5_path=lead_gp5,
                bar_feats=bar_feats,
                slot_feats=slot_feats,
                lead_bars=lead_bars,
                bar_lengths=bar_lengths,
                lead_tuning=lead_tuning,
                chroma_shift=chroma_shift,
            )
        )
    return pairs


def build_token_alignment(
    bars: list[list[int]],
    bar_lengths: list[Fraction],
    vocab: LeadVocab,
) -> tuple[list[int], list[int], list[int], list[list[float]]]:
    """Flatten per-bar tokens with BOS/EOS and exact bar/slot/progress metadata per input token."""
    tokens = [vocab.bos_id]
    bar_ids = [0]
    slot_ids = [0]
    prog_feats = [[0.0, 1.0, 0.0]]

    for bi, (bar_toks, bar_len) in enumerate(zip(bars, bar_lengths)):
        elapsed = Fraction(0)
        pending_dur = Fraction(0)
        for tid in bar_toks:
            frac = float(min(Fraction(1), elapsed / bar_len)) if bar_len > 0 else 0.0
            rem = max(0.0, 1.0 - frac)
            slot = min(BACKING_SLOTS - 1, int(BACKING_SLOTS * frac))
            at_end = 1.0 if elapsed >= bar_len else 0.0

            tokens.append(tid)
            bar_ids.append(bi)
            slot_ids.append(slot)
            prog_feats.append([frac, rem, at_end])

            if tid in vocab.dur_ticks_by_id:
                pending_dur = vocab.dur_ticks_by_id[tid]
                elapsed = elapsed + pending_dur

    tokens.append(vocab.eos_id)
    bar_ids.append(len(bars) - 1)
    slot_ids.append(BACKING_SLOTS - 1)
    prog_feats.append([1.0, 0.0, 1.0])
    return tokens, bar_ids, slot_ids, prog_feats


def valid_transpose_range(bars: list[list[int]], vocab: LeadVocab, max_shift: int = 4) -> list[int]:
    frets = [
        int(vocab.itos[tid][5:])
        for bar in bars
        for tid in bar
        if vocab.itos[tid].startswith("FRET:") and vocab.itos[tid][5:].isdigit()
    ]
    if not frets:
        return [0]
    lo = max(-max_shift, -min(frets))
    hi = min(max_shift, 24 - max(frets))
    return list(range(lo, hi + 1))


# ---------------------------------------------------------------- model

class SoloTransformer(nn.Module):
    """Bar-conditioned Transformer decoder: backing bars -> lead tab tokens."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 192,
        nhead: int = 4,
        enc_layers: int = 2,
        dec_layers: int = 4,
        dim_ff: int = 512,
        dropout: float = 0.15,
        max_bars: int = 64,
        max_len: int = 768,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.max_bars = max_bars
        self.max_len = max_len

        self.bar_in = nn.Sequential(
            nn.Linear(BAR_FEAT_DIM, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )
        self.bar_pos_emb = nn.Embedding(max_bars, d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_ff,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.backing_encoder = nn.TransformerEncoder(enc_layer, num_layers=enc_layers)

        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.tok_pos_emb = nn.Embedding(max_len, d_model)
        self.slot_proj = nn.Linear(SLOT_FEAT_DIM, d_model)
        self.prog_proj = nn.Linear(3, d_model)
        self.in_norm = nn.LayerNorm(d_model)
        self.in_drop = nn.Dropout(dropout)

        dec_layer = nn.TransformerDecoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_ff,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(dec_layer, num_layers=dec_layers)
        self.out_norm = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size)

    def encode_backing(self, bar_feats: torch.Tensor, bar_pad_mask: torch.Tensor | None = None) -> torch.Tensor:
        bsz, n_bars, _ = bar_feats.shape
        pos = torch.arange(n_bars, device=bar_feats.device).clamp(max=self.max_bars - 1)
        x = self.bar_in(bar_feats) + self.bar_pos_emb(pos).unsqueeze(0)
        return self.backing_encoder(x, src_key_padding_mask=bar_pad_mask)

    def forward(
        self,
        bar_feats: torch.Tensor,         # [B, N_bars, BAR_FEAT_DIM]
        slot_feats: torch.Tensor,        # [B, N_bars, 4, SLOT_FEAT_DIM]
        bar_pad_mask: torch.Tensor,      # [B, N_bars] True where padded
        inp_tokens: torch.Tensor,        # [B, T]
        inp_bar_ids: torch.Tensor,       # [B, T]
        inp_slot_ids: torch.Tensor,      # [B, T]
        inp_prog: torch.Tensor,          # [B, T, 3]
        tok_pad_mask: torch.Tensor,      # [B, T] True where padded
    ) -> torch.Tensor:
        mem = self.encode_backing(bar_feats, bar_pad_mask)
        bsz, seq_len = inp_tokens.shape
        pos = torch.arange(seq_len, device=inp_tokens.device).clamp(max=self.max_len - 1)

        # Gather current-bar encoded backing vector and current-slot harmonic vector
        b_idx = torch.arange(bsz, device=inp_tokens.device).unsqueeze(1).expand(bsz, seq_len)
        cur_bar_mem = mem[b_idx, inp_bar_ids]
        cur_slot = slot_feats[b_idx, inp_bar_ids, inp_slot_ids]

        x = (
            self.tok_emb(inp_tokens)
            + self.tok_pos_emb(pos).unsqueeze(0)
            + cur_bar_mem
            + self.slot_proj(cur_slot)
            + self.prog_proj(inp_prog)
        )
        x = self.in_drop(self.in_norm(x))

        causal = nn.Transformer.generate_square_subsequent_mask(seq_len, device=inp_tokens.device, dtype=torch.bool)
        h = self.decoder(
            tgt=x,
            memory=mem,
            tgt_mask=causal,
            tgt_key_padding_mask=tok_pad_mask,
            memory_key_padding_mask=bar_pad_mask,
        )
        return self.lm_head(self.out_norm(h))


# ---------------------------------------------------------------- training

@dataclass
class TrainWindow:
    pair_idx: int
    start_bar: int
    end_bar: int
    shifts: list[int]


def build_windows(pairs: list[SoloPair], vocab: LeadVocab, window_bars: int = 8, stride: int = 2) -> list[TrainWindow]:
    windows: list[TrainWindow] = []
    for idx, pair in enumerate(pairs):
        n = len(pair.lead_bars)
        if n <= window_bars:
            windows.append(TrainWindow(idx, 0, n, valid_transpose_range(pair.lead_bars, vocab)))
        else:
            starts = list(range(0, n - window_bars + 1, stride))
            if starts[-1] != n - window_bars:
                starts.append(n - window_bars)
            for s in starts:
                sub = pair.lead_bars[s:s + window_bars]
                windows.append(TrainWindow(idx, s, s + window_bars, valid_transpose_range(sub, vocab)))
    return windows


def collate_windows(
    batch: list[tuple[SoloPair, int, int, int]],
    vocab: LeadVocab,
    max_len: int = 768,
) -> dict[str, torch.Tensor]:
    max_bars = max(end - start for _, start, end, _ in batch)
    bar_feats_list, slot_feats_list, bar_pad_list = [], [], []
    inp_list, tgt_list, bar_id_list, slot_id_list, prog_list = [], [], [], [], []

    for pair, start, end, shift in batch:
        bf, sf = transpose_backing_features(pair.bar_feats[start:end], pair.slot_feats[start:end], shift)
        sub_bars = [
            [vocab.transpose_token(tid, shift) for tid in bar]
            for bar in pair.lead_bars[start:end]
        ]
        toks, bids, sids, progs = build_token_alignment(sub_bars, pair.bar_lengths[start:end], vocab)
        # Truncate safely if a very dense window exceeds max_len + 1
        if len(toks) > max_len + 1:
            toks = toks[:max_len + 1]
            bids = bids[:max_len + 1]
            sids = sids[:max_len + 1]
            progs = progs[:max_len + 1]

        inp_list.append(toks[:-1])
        tgt_list.append(toks[1:])
        bar_id_list.append(bids[:-1])
        slot_id_list.append(sids[:-1])
        prog_list.append(progs[:-1])

        nb = bf.shape[0]
        pad_b = max_bars - nb
        if pad_b > 0:
            bf = torch.cat([bf, torch.zeros(pad_b, BAR_FEAT_DIM)], dim=0)
            sf = torch.cat([sf, torch.zeros(pad_b, BACKING_SLOTS, SLOT_FEAT_DIM)], dim=0)
        bar_feats_list.append(bf)
        slot_feats_list.append(sf)
        bar_pad_list.append([False] * nb + [True] * pad_b)

    max_t = max(len(x) for x in inp_list)
    bsz = len(batch)
    inp_t = torch.full((bsz, max_t), vocab.pad_id, dtype=torch.long)
    tgt_t = torch.full((bsz, max_t), vocab.pad_id, dtype=torch.long)
    bid_t = torch.zeros((bsz, max_t), dtype=torch.long)
    sid_t = torch.zeros((bsz, max_t), dtype=torch.long)
    prog_t = torch.zeros((bsz, max_t, 3), dtype=torch.float32)
    tok_pad = torch.ones((bsz, max_t), dtype=torch.bool)

    for i in range(bsz):
        L = len(inp_list[i])
        inp_t[i, :L] = torch.tensor(inp_list[i], dtype=torch.long)
        tgt_t[i, :L] = torch.tensor(tgt_list[i], dtype=torch.long)
        bid_t[i, :L] = torch.tensor(bar_id_list[i], dtype=torch.long)
        sid_t[i, :L] = torch.tensor(slot_id_list[i], dtype=torch.long)
        prog_t[i, :L] = torch.tensor(prog_list[i], dtype=torch.float32)
        tok_pad[i, :L] = False

    return {
        "bar_feats": torch.stack(bar_feats_list),
        "slot_feats": torch.stack(slot_feats_list),
        "bar_pad_mask": torch.tensor(bar_pad_list, dtype=torch.bool),
        "inp_tokens": inp_t,
        "tgt_tokens": tgt_t,
        "inp_bar_ids": bid_t,
        "inp_slot_ids": sid_t,
        "inp_prog": prog_t,
        "tok_pad_mask": tok_pad,
    }


def evaluate_nll(
    model: SoloTransformer,
    pairs: list[SoloPair],
    vocab: LeadVocab,
    window_bars: int = 8,
    token_filter: set[int] | None = None,
) -> float:
    model.eval()
    total_loss = 0.0
    total_toks = 0
    with torch.no_grad():
        for pair in pairs:
            n = len(pair.lead_bars)
            for s in range(0, n, window_bars):
                e = min(n, s + window_bars)
                batch = collate_windows([(pair, s, e, 0)], vocab, max_len=model.max_len)
                logits = model(
                    batch["bar_feats"], batch["slot_feats"], batch["bar_pad_mask"],
                    batch["inp_tokens"], batch["inp_bar_ids"], batch["inp_slot_ids"],
                    batch["inp_prog"], batch["tok_pad_mask"],
                )
                tgts = batch["tgt_tokens"].reshape(-1)
                per_tok = F.cross_entropy(
                    logits.reshape(-1, logits.size(-1)),
                    tgts,
                    ignore_index=vocab.pad_id,
                    reduction="none",
                )
                if token_filter is not None:
                    mask = torch.tensor([int(t.item()) in token_filter for t in tgts], dtype=torch.bool)
                else:
                    mask = tgts != vocab.pad_id
                total_loss += float(per_tok[mask].sum().item())
                total_toks += int(mask.sum().item())
    return total_loss / max(1, total_toks)


def train_model(
    train_pairs: list[SoloPair],
    vocab: LeadVocab,
    *,
    epochs: int = 90,
    batch_size: int = 16,
    lr: float = 8e-4,
    window_bars: int = 8,
    stride: int = 2,
    seed: int = 42,
    transpose_aug: bool = True,
) -> tuple[SoloTransformer, dict]:
    random.seed(seed)
    torch.manual_seed(seed)

    model = SoloTransformer(vocab_size=len(vocab))
    n_params = sum(p.numel() for p in model.parameters())
    windows = build_windows(train_pairs, vocab, window_bars=window_bars, stride=stride)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)

    t0 = time.time()
    history: list[dict] = []
    for epoch in range(1, epochs + 1):
        model.train()
        order = list(range(len(windows)))
        random.shuffle(order)
        ep_loss = 0.0
        ep_toks = 0
        for i in range(0, len(order), batch_size):
            chunk = [windows[j] for j in order[i:i + batch_size]]
            items = []
            for w in chunk:
                shift = random.choice(w.shifts) if transpose_aug else 0
                items.append((train_pairs[w.pair_idx], w.start_bar, w.end_bar, shift))
            batch = collate_windows(items, vocab, max_len=model.max_len)
            opt.zero_grad(set_to_none=True)
            logits = model(
                batch["bar_feats"], batch["slot_feats"], batch["bar_pad_mask"],
                batch["inp_tokens"], batch["inp_bar_ids"], batch["inp_slot_ids"],
                batch["inp_prog"], batch["tok_pad_mask"],
            )
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                batch["tgt_tokens"].reshape(-1),
                ignore_index=vocab.pad_id,
                label_smoothing=0.05,
            )
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            toks = int((batch["tgt_tokens"] != vocab.pad_id).sum().item())
            ep_loss += float(loss.item()) * toks
            ep_toks += toks
        sched.step()
        avg = ep_loss / max(1, ep_toks)
        if epoch == 1 or epoch % 15 == 0 or epoch == epochs:
            history.append({"epoch": epoch, "train_loss": round(avg, 4), "elapsed_s": round(time.time() - t0, 1)})
            print(f"  epoch {epoch:3d}/{epochs}  train_loss={avg:.4f}  elapsed={time.time() - t0:.1f}s", flush=True)

    train_nll = evaluate_nll(model, train_pairs, vocab, window_bars=window_bars)
    return model, {
        "params": n_params,
        "windows": len(windows),
        "epochs": epochs,
        "train_time_s": round(time.time() - t0, 2),
        "final_train_nll": round(train_nll, 4),
        "history": history,
    }


# ---------------------------------------------------------------- generation

def _sample_from_logits(
    logits: torch.Tensor,
    allowed_ids: list[int] | None,
    temperature: float,
    top_p: float,
    gen: torch.Generator,
) -> int:
    work = logits.clone()
    if allowed_ids is not None:
        mask = torch.full_like(work, float("-inf"))
        idx = torch.tensor(allowed_ids, dtype=torch.long, device=work.device)
        mask[idx] = work[idx]
        work = mask
    if temperature <= 1e-4:
        return int(torch.argmax(work).item())
    probs = F.softmax(work / temperature, dim=-1)
    sorted_p, sorted_i = torch.sort(probs, descending=True)
    cdf = torch.cumsum(sorted_p, dim=-1)
    keep = cdf <= top_p
    keep[0] = True
    filtered_p = sorted_p * keep.float()
    filtered_p = filtered_p / filtered_p.sum().clamp(min=1e-8)
    pick = torch.multinomial(filtered_p, 1, generator=gen)
    return int(sorted_i[pick].item())


def generate_lead_bars(
    model: SoloTransformer,
    bar_feats: torch.Tensor,         # [n_bars, BAR_FEAT_DIM]
    slot_feats: torch.Tensor,        # [n_bars, 4, SLOT_FEAT_DIM]
    bar_lengths: list[Fraction],
    vocab: LeadVocab,
    *,
    grammar_guided: bool = True,
    temperature: float = 0.85,
    top_p: float = 0.92,
    seed: int = 123,
    context_bars: int = 6,
) -> list[list[int]]:
    """Generate a full lead track bar-by-bar using ONLY backing features.

    Generates bar-by-bar with a rolling context window of the previous `context_bars`
    bars so arbitrarily long solos stay inside the model's trained context length.
    """
    model.eval()
    gen = torch.Generator().manual_seed(seed)
    n_bars = bar_feats.shape[0]
    generated_bars: list[list[int]] = []
    ringing_strings: set[int] = set()

    with torch.no_grad():
        for bi in range(n_bars):
            ctx_start = max(0, bi - (context_bars - 1))
            ctx_end = min(n_bars, ctx_start + max(context_bars, bi - ctx_start + 1))
            # Include up to 2 lookahead backing bars for harmonic anticipation
            ctx_end = min(n_bars, max(ctx_end, bi + 3))
            local_bi = bi - ctx_start

            bf = bar_feats[ctx_start:ctx_end].unsqueeze(0)
            sf = slot_feats[ctx_start:ctx_end].unsqueeze(0)
            b_pad = torch.zeros((1, bf.shape[1]), dtype=torch.bool)
            mem = model.encode_backing(bf, b_pad)

            # Seed decoder with previously generated bars in context
            prev_bars = generated_bars[ctx_start:bi]
            toks, bids, sids, progs = build_token_alignment(
                prev_bars, bar_lengths[ctx_start:bi], vocab
            )
            # Strip trailing <EOS> from context prefix
            toks, bids, sids, progs = toks[:-1], bids[:-1], sids[:-1], progs[:-1]

            # Start current bar
            cur_bar: list[int] = [vocab.bar_id]
            toks.append(vocab.bar_id)
            bids.append(local_bi)
            sids.append(0)
            progs.append([0.0, 1.0, 0.0])

            bar_len = bar_lengths[bi]
            elapsed = Fraction(0)
            # Grammar state: EXPECT_DUR | EXPECT_NOTE_OR_REST | EXPECT_FRET | AFTER_NOTE
            state = "EXPECT_DUR"
            beat_strings: set[int] = set()
            beat_frets: list[int] = []
            beat_fx_used: set[int] = set()
            cur_string: int | None = None
            tuplet_rem: tuple[int, int] | None = None  # (tuplet_enters, remaining_in_group)
            next_ringing: set[int] = set()

            max_bar_tokens = 256
            for _ in range(max_bar_tokens):
                # Keep sequence within model.max_len
                if len(toks) >= model.max_len:
                    keep = model.max_len - 1
                    toks, bids, sids, progs = toks[-keep:], bids[-keep:], sids[-keep:], progs[-keep:]

                seq_len = len(toks)
                inp_t = torch.tensor([toks], dtype=torch.long)
                bid_t = torch.tensor([bids], dtype=torch.long)
                sid_t = torch.tensor([sids], dtype=torch.long)
                prog_t = torch.tensor([progs], dtype=torch.float32)
                pos = torch.arange(seq_len).clamp(max=model.max_len - 1)
                cur_bar_mem = mem[0, bid_t[0]].unsqueeze(0)
                cur_slot = sf[0, bid_t[0], sid_t[0]].unsqueeze(0)
                x = (
                    model.tok_emb(inp_t)
                    + model.tok_pos_emb(pos).unsqueeze(0)
                    + cur_bar_mem
                    + model.slot_proj(cur_slot)
                    + model.prog_proj(prog_t)
                )
                x = model.in_norm(x)
                causal = nn.Transformer.generate_square_subsequent_mask(seq_len, dtype=torch.bool)
                h = model.decoder(tgt=x, memory=mem, tgt_mask=causal)
                logits = model.lm_head(model.out_norm(h[0, -1]))

                allowed: list[int] | None = None
                if grammar_guided:
                    rem = bar_len - elapsed
                    if state == "EXPECT_DUR":
                        if rem <= 0:
                            allowed = [vocab.eob_id]
                        elif tuplet_rem is not None:
                            # Complete an open tuplet group cleanly so ticks stay exact
                            t_val, t_ent, t_left = tuplet_rem
                            dtid = vocab.stoi[duration_token(t_val, False, t_ent)]
                            allowed = [dtid]
                        else:
                            fit = []
                            for tid in vocab.dur_ids:
                                val, dotted, tup = parse_duration_token(vocab.itos[tid])
                                dt = vocab.dur_ticks_by_id[tid]
                                if tup == 1:
                                    if dt <= rem:
                                        fit.append(tid)
                                else:
                                    # Only start a tuplet if a full group of `tup` notes fits!
                                    if dt * tup <= rem:
                                        fit.append(tid)
                            allowed = fit or [vocab.eob_id]
                    elif state == "EXPECT_NOTE_OR_REST":
                        allowed = [vocab.rest_id, *vocab.str_ids]
                    elif state == "EXPECT_FRET":
                        allowed = []
                        for fid in vocab.fret_num_ids:
                            fnum = int(vocab.itos[fid][5:])
                            # Enforce playable chord stretch (<=5 frets across fretted notes)
                            if fnum > 0 and beat_frets:
                                non_open = [f for f in beat_frets if f > 0]
                                if non_open and (max(*non_open, fnum) - min(*non_open, fnum)) > 5:
                                    continue
                            allowed.append(fid)
                        if cur_string in ringing_strings:
                            allowed.append(vocab.tie_id)
                        allowed.append(vocab.dead_id)
                    elif state == "AFTER_NOTE":
                        rem = bar_len - elapsed
                        has_bend = bool(beat_fx_used & vocab.bend_ids)
                        has_slide = bool(beat_fx_used & vocab.slide_ids)
                        allowed = [
                            tid for tid in vocab.fx_ids
                            if tid not in beat_fx_used
                            and not (has_bend and tid in vocab.bend_ids)
                            and not (has_slide and tid in vocab.slide_ids)
                        ]
                        # Limit simultaneous chord notes to 2 for natural lead playability
                        if len(beat_strings) < 2:
                            allowed += [sid for sid in vocab.str_ids if int(vocab.itos[sid][4:]) not in beat_strings]
                        if rem <= 0:
                            allowed.append(vocab.eob_id)
                        elif tuplet_rem is not None:
                            t_val, t_ent, _ = tuplet_rem
                            allowed.append(vocab.stoi[duration_token(t_val, False, t_ent)])
                        else:
                            for tid in vocab.dur_ids:
                                val, dotted, tup = parse_duration_token(vocab.itos[tid])
                                dt = vocab.dur_ticks_by_id[tid]
                                if (tup == 1 and dt <= rem) or (tup != 1 and dt * tup <= rem):
                                    allowed.append(tid)
                else:
                    # Raw unconstrained: only disallow PAD/BOS so we truly measure model's raw syntax/rhythm
                    allowed = [i for i in range(len(vocab)) if i not in (vocab.pad_id, vocab.bos_id, vocab.bar_id)]

                nxt = _sample_from_logits(logits, allowed, temperature, top_p, gen)
                cur_bar.append(nxt)

                if nxt in (vocab.eob_id, vocab.eos_id):
                    if state == "AFTER_NOTE":
                        ringing_strings = next_ringing
                    break

                # Update grammar & timing state
                tok_str = vocab.itos[nxt]
                if tok_str.startswith("DUR:"):
                    if state == "AFTER_NOTE":
                        ringing_strings = next_ringing
                    val, dotted, tup = parse_duration_token(tok_str)
                    dt = vocab.dur_ticks_by_id[nxt]
                    elapsed = elapsed + dt
                    if tup != 1:
                        if tuplet_rem is None:
                            tuplet_rem = (val, tup, tup - 1) if tup > 1 else None
                        else:
                            t_val, t_ent, t_left = tuplet_rem
                            tuplet_rem = (t_val, t_ent, t_left - 1) if t_left > 1 else None
                    else:
                        tuplet_rem = None
                    beat_strings = set()
                    beat_frets = []
                    beat_fx_used = set()
                    next_ringing = set()
                    cur_string = None
                    state = "EXPECT_NOTE_OR_REST"
                elif nxt == vocab.rest_id:
                    ringing_strings = set()
                    next_ringing = set()
                    state = "EXPECT_DUR"
                elif tok_str.startswith("STR:"):
                    cur_string = int(tok_str[4:])
                    beat_strings.add(cur_string)
                    beat_fx_used = set()
                    state = "EXPECT_FRET"
                elif tok_str.startswith("FRET:"):
                    f_raw = tok_str[5:]
                    if f_raw.isdigit():
                        beat_frets.append(int(f_raw))
                        if cur_string is not None:
                            next_ringing.add(cur_string)
                    elif f_raw == "TIE" and cur_string is not None:
                        next_ringing.add(cur_string)
                    state = "AFTER_NOTE"
                elif tok_str.startswith("FX:") or tok_str.startswith("BE:"):
                    beat_fx_used.add(nxt)
                    state = "AFTER_NOTE"

                frac = float(min(Fraction(1), elapsed / bar_len)) if bar_len > 0 else 0.0
                rem_f = max(0.0, 1.0 - frac)
                slot = min(BACKING_SLOTS - 1, int(BACKING_SLOTS * frac))
                at_end = 1.0 if elapsed >= bar_len else 0.0
                toks.append(nxt)
                bids.append(local_bi)
                sids.append(slot)
                progs.append([frac, rem_f, at_end])

            if cur_bar[-1] != vocab.eob_id:
                cur_bar.append(vocab.eob_id)
            generated_bars.append(cur_bar)

    return generated_bars


# ---------------------------------------------------------------- evaluation & verification

def evaluate_generated_lead(
    lead_tex: str,
    backing_song: gp.Song,
    syntax_issues: int,
    reference_lead: gp.Song | None = None,
) -> dict:
    """Decode generated tabtex and compute alignment, playability, and harmonic metrics."""
    report: dict = {"decodes_cleanly": False, "syntax_issues": syntax_issues}
    try:
        lead_song = tabtex.decode(lead_tex)
        buf = BytesIO()
        gp.write(lead_song, buf, version=(5, 1, 0))
        reopened = gp.parse(BytesIO(buf.getvalue()))
    except Exception as exc:
        report["decode_error"] = f"{type(exc).__name__}: {exc}"
        return report

    report["decodes_cleanly"] = True
    lead_tr = reopened.tracks[0]
    n_expected = len(backing_song.measureHeaders)
    n_actual = len(reopened.measureHeaders)
    report["expected_bars"] = n_expected
    report["actual_bars"] = n_actual
    report["measure_layout_matches"] = (
        reopened.tempo == backing_song.tempo
        and extract_solos.measure_layout(reopened) == extract_solos.measure_layout(backing_song)
    )

    # Bar-by-bar rhythmic duration accuracy
    exact_bars = 0
    tick_errors: list[float] = []
    for h, m in zip(reopened.measureHeaders, lead_tr.measures):
        dur = sum((b.duration.time for b in m.voices[0].beats), Fraction(0))
        err = abs(float(dur - h.length))
        tick_errors.append(err)
        if dur == h.length:
            exact_bars += 1
    report["exact_duration_bars"] = exact_bars
    report["exact_duration_rate"] = round(exact_bars / max(1, n_expected), 4)
    report["mean_abs_tick_error"] = round(sum(tick_errors) / max(1, len(tick_errors)), 2)

    # Playability checks
    tuning = {s.number: s.value for s in lead_tr.strings}
    total_notes = 0
    rest_beats = 0
    total_beats = 0
    bends = 0
    vibratos = 0
    slides = 0
    hammers = 0
    out_of_range_frets = 0
    out_of_range_strings = 0
    dangling_ties = 0
    impossible_stretches = 0
    frets_played: list[int] = []
    strings_played: list[int] = []
    midi_pitches: list[int] = []
    bar_lead_pcs: list[Counter] = [Counter() for _ in range(n_actual)]

    active_strings: set[int] = set()
    for bi, meas in enumerate(lead_tr.measures):
        for beat in meas.voices[0].beats:
            total_beats += 1
            if not beat.notes:
                rest_beats += 1
                active_strings = set()
                continue
            cur_strings = set()
            chord_frets = []
            for note in beat.notes:
                total_notes += 1
                if not 1 <= note.string <= 6:
                    out_of_range_strings += 1
                if note.type == gp.NoteType.tie:
                    if note.string not in active_strings:
                        dangling_ties += 1
                    cur_strings.add(note.string)
                elif note.type == gp.NoteType.normal:
                    cur_strings.add(note.string)
                    if not 0 <= note.value <= 24:
                        out_of_range_frets += 1
                    frets_played.append(note.value)
                    strings_played.append(note.string)
                    if note.value > 0:
                        chord_frets.append(note.value)
                    midi = tuning.get(note.string, 40) + lead_tr.offset + note.value
                    midi_pitches.append(midi)
                    bar_lead_pcs[bi][midi % 12] += float(beat.duration.time)
                if note.effect.bend and note.effect.bend.points:
                    bends += 1
                if note.effect.vibrato or beat.effect.vibrato:
                    vibratos += 1
                if note.effect.slides:
                    slides += 1
                if note.effect.hammer:
                    hammers += 1
            if len(chord_frets) >= 2 and (max(chord_frets) - min(chord_frets)) > 5:
                impossible_stretches += 1
            active_strings = cur_strings

    # Harmonic alignment against backing chords (per bar and song-wide)
    bar_back_pcs: list[set[int]] = [set() for _ in range(n_expected)]
    song_back_pcs: set[int] = set()
    for tr in backing_song.tracks:
        if tr.isPercussionTrack or not tr.strings:
            continue
        bt = {s.number: s.value for s in tr.strings}
        for bi, meas in enumerate(tr.measures):
            for beat in meas.voices[0].beats:
                for note in beat.notes:
                    if note.type in (gp.NoteType.normal, gp.NoteType.tie):
                        pc = (bt.get(note.string, 40) + tr.offset + note.value) % 12
                        bar_back_pcs[bi].add(pc)
                        song_back_pcs.add(pc)

    in_bar_wt = sum(
        wt for bi in range(min(n_actual, n_expected))
        for pc, wt in bar_lead_pcs[bi].items() if pc in bar_back_pcs[bi]
    )
    in_song_wt = sum(
        wt for bi in range(n_actual)
        for pc, wt in bar_lead_pcs[bi].items() if pc in song_back_pcs
    )
    tot_wt = sum(wt for c in bar_lead_pcs for wt in c.values()) or 1.0

    lead_pc_dist = Counter()
    for c in bar_lead_pcs:
        lead_pc_dist.update(c)
    top_pcs = [tabtex.NOTES[pc] for pc, _ in lead_pc_dist.most_common(6)]

    report.update({
        "total_beats": total_beats,
        "rest_beats": rest_beats,
        "total_notes": total_notes,
        "fretted_notes": len(frets_played),
        "fret_min": min(frets_played) if frets_played else None,
        "fret_max": max(frets_played) if frets_played else None,
        "unique_frets": len(set(frets_played)),
        "unique_pitches": len(set(midi_pitches)),
        "strings_used": sorted(set(strings_played)),
        "bends": bends,
        "vibratos": vibratos,
        "slides": slides,
        "hammers": hammers,
        "out_of_range_frets": out_of_range_frets,
        "out_of_range_strings": out_of_range_strings,
        "dangling_ties": dangling_ties,
        "impossible_chord_stretches": impossible_stretches,
        "playable_notation": (
            report["measure_layout_matches"]
            and exact_bars == n_expected
            and out_of_range_frets == 0
            and out_of_range_strings == 0
            and dangling_ties == 0
            and impossible_stretches == 0
            and len(frets_played) > 0
        ),
        "in_bar_backing_pc_rate": round(in_bar_wt / tot_wt, 4),
        "in_song_backing_pc_rate": round(in_song_wt / tot_wt, 4),
        "top_pitch_classes": top_pcs,
    })

    if reference_lead is not None:
        ref_tr = reference_lead.tracks[0]
        ref_notes = sum(len(b.notes) for m in ref_tr.measures for b in m.voices[0].beats)
        ref_bends = sum(
            1 for m in ref_tr.measures for b in m.voices[0].beats
            for n in b.notes if n.effect.bend and n.effect.bend.points
        )
        report["reference_notes"] = ref_notes
        report["reference_bends"] = ref_bends
    return report


def export_combined_listening_gp5(
    backing_gp5_path: Path,
    lead_tex: str,
    out_gp5_path: Path,
) -> dict:
    """Merge generated lead track + original backing tracks into one verified GP5 file."""
    backing = gp.parse(str(backing_gp5_path))
    lead = tabtex.decode(lead_tex)
    if len(lead.measureHeaders) != len(backing.measureHeaders):
        raise ValueError(
            f"bar count mismatch: lead has {len(lead.measureHeaders)}, backing has {len(backing.measureHeaders)}"
        )

    # Combine via tabtex text so MIDI channels, measure headers, and tempos stay consistent
    backing_text = tabtex.encode(backing)
    lead_lines = lead_tex.splitlines()
    track_start = next(i for i, line in enumerate(lead_lines) if line.startswith("\\track "))
    lead_track_block = "\n".join(lead_lines[track_start:])
    combined_tex = backing_text.rstrip() + "\n" + lead_track_block + "\n"

    # Put the generated lead FIRST so it opens on top in Guitar Pro / MuseScore / TuxGuitar
    backing_lines = backing_text.splitlines()
    b_track_start = next(i for i, line in enumerate(backing_lines) if line.startswith("\\track "))
    header_block = "\n".join(backing_lines[:b_track_start])
    backing_tracks_block = "\n".join(backing_lines[b_track_start:])
    combined_tex = header_block + "\n" + lead_track_block + "\n" + backing_tracks_block + "\n"

    combined_song = tabtex.decode(combined_tex)
    # Give lead track slightly prominent volume while keeping backing balanced
    combined_song.tracks[0].channel.volume = 15
    for tr in combined_song.tracks[1:]:
        tr.channel.volume = 11

    buf = BytesIO()
    gp.write(combined_song, buf, version=(5, 1, 0))
    binary = buf.getvalue()
    reopened = gp.parse(BytesIO(binary))

    # Strict round-trip verification against backing-input.gp5
    if reopened.tempo != backing.tempo:
        raise ValueError(f"tempo mismatch after export: {reopened.tempo} != {backing.tempo}")
    if extract_solos.measure_layout(reopened) != extract_solos.measure_layout(backing):
        raise ValueError("combined GP5 measure layout differs from backing-input.gp5")
    if len(reopened.tracks) != 1 + len(backing.tracks):
        raise ValueError("combined GP5 track count mismatch")
    for before, after in zip(backing.tracks, reopened.tracks[1:]):
        if (
            before.channel.instrument != after.channel.instrument
            or before.offset != after.offset
            or [s.value for s in before.strings] != [s.value for s in after.strings]
            or list(extract_solos.note_events(before)) != list(extract_solos.note_events(after))
        ):
            raise ValueError(f"backing track {before.name!r} changed during combined export")

    out_gp5_path.parent.mkdir(parents=True, exist_ok=True)
    out_gp5_path.write_bytes(binary)
    return {
        "combined_gp5": str(out_gp5_path),
        "bytes": len(binary),
        "tracks": [
            {
                "number": t.number,
                "name": t.name.strip(),
                "instrument": t.channel.instrument,
                "strings": [s.value for s in t.strings],
                "notes": sum(len(b.notes) for m in t.measures for b in m.voices[0].beats),
            }
            for t in reopened.tracks
        ],
        "measure_layout_verified": True,
        "backing_note_events_verified": True,
    }


def bar_difference_count(bars_a: list[list[int]], bars_b: list[list[int]]) -> int:
    return sum(a != b for a, b in zip(bars_a, bars_b))


# ---------------------------------------------------------------- CLI

def run_holdout(args: argparse.Namespace) -> int:
    vocab = LeadVocab()
    all_pairs = load_dataset(args.dataset, vocab)
    holdout_pairs = [p for p in all_pairs if matches_holdout(p.song_key, p.source, args.holdout)]
    train_pairs = [p for p in all_pairs if not matches_holdout(p.song_key, p.source, args.holdout)]

    if not holdout_pairs:
        print(f"No examples matched holdout={args.holdout}", file=sys.stderr)
        return 1
    train_songs = {p.song_key for p in train_pairs}
    eval_songs = {p.song_key for p in holdout_pairs}
    overlap = train_songs & eval_songs
    if overlap:
        raise RuntimeError(f"Song-level leakage detected: {overlap}")

    print(
        f"Loaded {len(all_pairs)} pairs: "
        f"train={len(train_pairs)} pairs ({len(train_songs)} songs, {sum(len(p.lead_bars) for p in train_pairs)} bars), "
        f"holdout={len(holdout_pairs)} pairs ({len(eval_songs)} songs, {sum(len(p.lead_bars) for p in holdout_pairs)} bars)"
    )
    print(f"Held-out examples: {[p.example for p in holdout_pairs]}")
    print(f"Vocab size: {len(vocab)} tokens")

    out_dir: Path = args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "checkpoint.pt"
    if args.checkpoint and args.checkpoint.is_file():
        ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        model = SoloTransformer(vocab_size=len(vocab))
        model.load_state_dict(ckpt["model"])
        train_stats = ckpt["train_stats"]
        print(f"Loaded checkpoint from {args.checkpoint}")
    else:
        model, train_stats = train_model(
            train_pairs,
            vocab,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            window_bars=args.window_bars,
            seed=args.seed,
            transpose_aug=not args.no_transpose_aug,
        )
        torch.save({"model": model.state_dict(), "vocab": vocab.itos, "train_stats": train_stats}, ckpt_path)
    holdout_nll = evaluate_nll(model, holdout_pairs, vocab, window_bars=args.window_bars)
    print(f"Train NLL={train_stats['final_train_nll']:.4f}  Holdout NLL={holdout_nll:.4f}")

    results: list[dict] = []
    for target in holdout_pairs:
        backing_song = tabtex.decode(target.backing_tex_path.read_text())
        ref_lead = tabtex.decode(target.lead_tex_path.read_text())

        # Infer tuning purely from backing (never peeking at target lead!)
        lead_tuning = infer_lead_tuning(backing_song)
        chroma_shift = 64 - lead_tuning[0]
        bar_feats, slot_feats = extract_backing_features(backing_song, chroma_shift=chroma_shift)
        bar_lengths = [Fraction(h.length) for h in backing_song.measureHeaders]

        # 1. Raw unconstrained generation (exposes raw rhythm/syntax fidelity)
        raw_bars = generate_lead_bars(
            model, bar_feats, slot_feats, bar_lengths, vocab,
            grammar_guided=False, temperature=args.temperature, top_p=args.top_p, seed=args.gen_seed,
        )
        raw_tex, raw_diag = build_lead_tex(
            backing_song, raw_bars, vocab, track_name="Generated Lead (Raw)", tuning=lead_tuning
        )
        raw_eval = evaluate_generated_lead(raw_tex, backing_song, raw_diag["syntax_issues"], ref_lead)

        # 2. Grammar-guided generation (exported for listening)
        guided_bars = generate_lead_bars(
            model, bar_feats, slot_feats, bar_lengths, vocab,
            grammar_guided=True, temperature=args.temperature, top_p=args.top_p, seed=args.gen_seed,
        )
        guided_tex, guided_diag = build_lead_tex(
            backing_song, guided_bars, vocab, track_name="Generated Lead", tuning=lead_tuning
        )
        guided_eval = evaluate_generated_lead(guided_tex, backing_song, guided_diag["syntax_issues"], ref_lead)

        # 3. Conditioning ablations on the HELD-OUT song (same model, same seed!)
        # 3a. Shuffled backing bars
        rng = random.Random(args.gen_seed + 99)
        perm = list(range(len(bar_lengths)))
        rng.shuffle(perm)
        if perm == list(range(len(bar_lengths))):
            perm = perm[1:] + perm[:1]
        shuf_bf = bar_feats[perm]
        shuf_sf = slot_feats[perm]
        shuf_bars = generate_lead_bars(
            model, shuf_bf, shuf_sf, bar_lengths, vocab,
            grammar_guided=True, temperature=args.temperature, top_p=args.top_p, seed=args.gen_seed,
        )
        shuf_tex, shuf_diag = build_lead_tex(
            backing_song, shuf_bars, vocab, track_name="Generated Lead (Shuffled)", tuning=lead_tuning
        )
        shuf_eval = evaluate_generated_lead(shuf_tex, backing_song, shuf_diag["syntax_issues"])

        # 3b. Transposed backing (+3 semitones) — evaluated against BOTH original & +3 backing!
        tr3_bf, tr3_sf = transpose_backing_features(bar_feats, slot_feats, +3)
        tr3_bars = generate_lead_bars(
            model, tr3_bf, tr3_sf, bar_lengths, vocab,
            grammar_guided=True, temperature=args.temperature, top_p=args.top_p, seed=args.gen_seed,
        )
        tr3_tex, tr3_diag = build_lead_tex(
            backing_song, tr3_bars, vocab, track_name="Generated Lead (+3 Backing)", tuning=lead_tuning
        )
        tr3_eval_vs_orig = evaluate_generated_lead(tr3_tex, backing_song, tr3_diag["syntax_issues"])
        # Shift lead tuning down by 3 semitones when evaluating against original backing = equivalent to +3 backing
        tr3_eval_vs_plus3 = evaluate_generated_lead(
            tr3_tex,
            _transpose_song_copy(backing_song, +3),
            tr3_diag["syntax_issues"],
        )

        # 3c. Zeroed backing features
        zero_bars = generate_lead_bars(
            model, torch.zeros_like(bar_feats), torch.zeros_like(slot_feats), bar_lengths, vocab,
            grammar_guided=True, temperature=args.temperature, top_p=args.top_p, seed=args.gen_seed,
        )
        zero_tex, zero_diag = build_lead_tex(
            backing_song, zero_bars, vocab, track_name="Generated Lead (Zeroed)", tuning=lead_tuning
        )
        zero_eval = evaluate_generated_lead(zero_tex, backing_song, zero_diag["syntax_issues"])

        # 3d. Holdout NLL ablation: real vs shuffled vs transposed +3 vs zeroed backing (all tokens & fret-only)
        fret_set = set(vocab.fret_num_ids)
        nll_real = evaluate_nll(model, [target], vocab, window_bars=args.window_bars)
        nll_shuf = _eval_single_nll(model, target, shuf_bf, shuf_sf, vocab, args.window_bars)
        nll_tr3 = _eval_single_nll(model, target, tr3_bf, tr3_sf, vocab, args.window_bars)
        nll_zero = _eval_single_nll(
            model, target, torch.zeros_like(bar_feats), torch.zeros_like(slot_feats), vocab, args.window_bars
        )
        fret_nll_real = evaluate_nll(model, [target], vocab, window_bars=args.window_bars, token_filter=fret_set)
        fret_nll_shuf = _eval_single_nll(model, target, shuf_bf, shuf_sf, vocab, args.window_bars, fret_set)
        fret_nll_tr3 = _eval_single_nll(model, target, tr3_bf, tr3_sf, vocab, args.window_bars, fret_set)
        fret_nll_zero = _eval_single_nll(
            model, target, torch.zeros_like(bar_feats), torch.zeros_like(slot_feats), vocab, args.window_bars, fret_set
        )

        # Export artifacts
        prefix = target.example
        (out_dir / f"{prefix}-lead-raw.tex").write_text(raw_tex)
        (out_dir / f"{prefix}-lead-generated.tex").write_text(guided_tex)
        gp.write(tabtex.decode(guided_tex), str(out_dir / f"{prefix}-lead-generated.gp5"), version=(5, 1, 0))
        combined_info = export_combined_listening_gp5(
            target.backing_gp5_path,
            guided_tex,
            out_dir / f"{prefix}-generated-with-backing.gp5",
        )

        # Ground-truth reference harmonic metrics for comparison
        ref_eval = evaluate_generated_lead(target.lead_tex_path.read_text(), backing_song, 0)

        ex_report = {
            "example": target.example,
            "song_key": target.song_key,
            "title": target.title,
            "bars": [target.first_bar, target.last_bar],
            "inferred_lead_tuning": lead_tuning,
            "reference_ground_truth": {
                "total_notes": ref_eval["total_notes"],
                "bends": ref_eval["bends"],
                "in_bar_backing_pc_rate": ref_eval["in_bar_backing_pc_rate"],
                "in_song_backing_pc_rate": ref_eval["in_song_backing_pc_rate"],
                "top_pitch_classes": ref_eval["top_pitch_classes"],
                "fret_range": [ref_eval["fret_min"], ref_eval["fret_max"]],
            },
            "raw_unconstrained": raw_eval,
            "grammar_guided": guided_eval,
            "conditioning_ablations": {
                "holdout_nll_real_backing": round(nll_real, 4),
                "holdout_nll_shuffled_backing": round(nll_shuf, 4),
                "holdout_nll_transposed_plus3_backing": round(nll_tr3, 4),
                "holdout_nll_zeroed_backing": round(nll_zero, 4),
                "fret_nll_real_backing": round(fret_nll_real, 4),
                "fret_nll_shuffled_backing": round(fret_nll_shuf, 4),
                "fret_nll_transposed_plus3_backing": round(fret_nll_tr3, 4),
                "fret_nll_zeroed_backing": round(fret_nll_zero, 4),
                "bars_changed_on_shuffle": bar_difference_count(guided_bars, shuf_bars),
                "bars_changed_on_transpose_plus3": bar_difference_count(guided_bars, tr3_bars),
                "bars_changed_on_zero_backing": bar_difference_count(guided_bars, zero_bars),
                "shuffled_in_bar_pc_rate": shuf_eval["in_bar_backing_pc_rate"],
                "shuffled_in_song_pc_rate": shuf_eval["in_song_backing_pc_rate"],
                "transposed_plus3_vs_orig_bar_pc_rate": tr3_eval_vs_orig["in_bar_backing_pc_rate"],
                "transposed_plus3_vs_plus3_bar_pc_rate": tr3_eval_vs_plus3["in_bar_backing_pc_rate"],
                "transposed_plus3_vs_orig_song_pc_rate": tr3_eval_vs_orig["in_song_backing_pc_rate"],
                "transposed_plus3_vs_plus3_song_pc_rate": tr3_eval_vs_plus3["in_song_backing_pc_rate"],
                "transposed_plus3_top_pcs": tr3_eval_vs_orig["top_pitch_classes"],
                "zeroed_in_bar_pc_rate": zero_eval["in_bar_backing_pc_rate"],
                "zeroed_in_song_pc_rate": zero_eval["in_song_backing_pc_rate"],
            },
            "combined_export": combined_info,
        }
        results.append(ex_report)

    summary = {
        "dataset": str(args.dataset),
        "holdout_query": args.holdout,
        "split": {
            "train_pairs": len(train_pairs),
            "train_songs": sorted(train_songs),
            "train_bars": sum(len(p.lead_bars) for p in train_pairs),
            "holdout_pairs": [p.example for p in holdout_pairs],
            "holdout_songs": sorted(eval_songs),
            "holdout_bars": sum(len(p.lead_bars) for p in holdout_pairs),
            "song_overlap": sorted(overlap),
        },
        "config": {
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "window_bars": args.window_bars,
            "transpose_aug": not args.no_transpose_aug,
            "temperature": args.temperature,
            "top_p": args.top_p,
            "seed": args.seed,
            "gen_seed": args.gen_seed,
            "vocab_size": len(vocab),
        },
        "training": train_stats,
        "holdout_nll": round(holdout_nll, 4),
        "results": results,
    }
    report_path = out_dir / "holdout-report.json"
    report_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nWrote report to {report_path}")
    for r in results:
        print(json.dumps(r, indent=2))
    return 0


def _transpose_song_copy(song: gp.Song, semitones: int) -> gp.Song:
    shifted = copy(song)
    shifted.tracks = []
    for tr in song.tracks:
        t = copy(tr)
        t.strings = [gp.GuitarString(s.number, s.value + semitones) for s in tr.strings]
        shifted.tracks.append(t)
    return shifted


def _eval_single_nll(
    model: SoloTransformer,
    pair: SoloPair,
    bar_feats: torch.Tensor,
    slot_feats: torch.Tensor,
    vocab: LeadVocab,
    window_bars: int,
    token_filter: set[int] | None = None,
) -> float:
    mod_pair = copy(pair)
    mod_pair.bar_feats = bar_feats
    mod_pair.slot_feats = slot_feats
    return evaluate_nll(model, [mod_pair], vocab, window_bars=window_bars, token_filter=token_filter)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("holdout", help="Train with song-level holdout and evaluate")
    p.add_argument("dataset", type=Path, help="Folder containing manifest.json and pair folders")
    p.add_argument("out", type=Path, help="Output folder for checkpoint, GP5, tex, and report")
    p.add_argument("--holdout", nargs="+", default=["seize-the-day"], help="Song key(s) to exclude from training")
    p.add_argument("--epochs", type=int, default=90)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=8e-4)
    p.add_argument("--window-bars", type=int, default=8)
    p.add_argument("--temperature", type=float, default=0.85)
    p.add_argument("--top-p", type=float, default=0.92)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--gen-seed", type=int, default=123)
    p.add_argument("--no-transpose-aug", action="store_true")
    p.add_argument("--checkpoint", type=Path, default=None, help="Reuse a saved checkpoint instead of retraining")
    args = ap.parse_args()
    return run_holdout(args)


if __name__ == "__main__":
    raise SystemExit(main())
