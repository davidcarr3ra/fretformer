#!/usr/bin/env python3
"""Shared notation tokenizer, tuning-aware backing features, and GP5 helpers.

Used across local corpus building (`build_corpus.py`), Modal GPU training
(`modal_train.py`), and local inference/verification.
"""

from __future__ import annotations

from collections import Counter
from copy import copy
from fractions import Fraction
from io import BytesIO
from pathlib import Path
import re
import sys
import math

import guitarpro as gp
import torch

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
    stem = re.sub(r"-\d+$", "", stem)
    stem = re.sub(r"-(?:v\d+|\d+)$", "", stem)
    raw = (title or "").strip().lower()
    if raw:
        key = re.sub(r"[^a-z0-9]+", "-", raw).strip("-")
    else:
        key = re.sub(r"[^a-z0-9]+", "-", stem).strip("-")
    key = re.sub(r"^the-", "", key)
    return ALIASES.get(key, key)


def matches_holdout(song_key: str, source: str, holdout_terms: list[str]) -> bool:
    stem = re.sub(r"[^a-z0-9]+", "-", Path(source).stem.lower()).strip("-")
    for term in holdout_terms:
        norm = re.sub(r"[^a-z0-9]+", "-", term.lower()).strip("-")
        norm = ALIASES.get(norm, norm)
        if norm and (norm == song_key or norm in song_key or norm in stem):
            return True
    return False


# ---------------------------------------------------------------- durations & bends

CANONICAL_DURATIONS: list[tuple[int, bool, int]] = [
    (1, False, 1),
    (1, True, 1),
    (2, False, 1),
    (2, True, 1),
    (2, False, 3),
    (4, False, 1),
    (4, True, 1),
    (4, False, 3),
    (8, False, 1),
    (8, True, 1),
    (8, False, 3),
    (8, False, 5),
    (8, False, 6),
    (16, False, 1),
    (16, True, 1),
    (16, False, 3),
    (16, False, 5),
    (16, False, 6),
    (16, False, 7),
    (32, False, 1),
    (32, True, 1),
    (32, False, 3),
    (32, False, 5),
    (32, False, 6),
    (32, False, 7),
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


GRACE_OFFSETS = (-3, -2, -1, 1, 2, 3)

EFFECT_TOKENS = [
    "FX:v", "FX:h", "FX:pm", "FX:st", "FX:lr", "FX:g", "FX:ac", "FX:hac",
    "FX:tt", "FX:tr", "FX:tbe",
    "FX:sl", "FX:ss", "FX:sib", "FX:sia", "FX:sou", "FX:sod",
    "FX:nh", "FX:ah", "FX:ph", "FX:th",
    "FX:tp8", "FX:tp16", "FX:tp32",
    *[f"GR:{d:+d}" for d in GRACE_OFFSETS],
    *sorted(BEND_SHAPES.keys()),
]


# ---------------------------------------------------------------- vocabulary

ROLE_TOKENS = ["<ROLE:SOLO>", "<ROLE:MELODY>", "<ROLE:RIFF>", "<ROLE:CHORDS>", "<ROLE:REST>"]
DENS_TOKENS = ["<DENS:SLOW>", "<DENS:MED>", "<DENS:FAST>"]
STYLE_TOKENS = ["<STYLE:A7X>", "<STYLE:METAL>", "<STYLE:OTHER>"]


class LeadVocab:
    """Compact structured guitar-tab vocabulary aligned 1:1 with `tabtex`."""

    SPECIAL = ["<PAD>", "<BOS>", "<EOS>", "<BAR>", "<EOB>", "REST", *ROLE_TOKENS, *DENS_TOKENS, *STYLE_TOKENS]

    def __init__(self) -> None:
        tokens = list(self.SPECIAL)
        tokens += [duration_token(v, d, t) for v, d, t in CANONICAL_DURATIONS]
        tokens += [f"STR:{s}" for s in range(1, 7)]
        tokens += [f"FRET:{f}" for f in range(0, 25)]
        tokens += ["FRET:TIE", "FRET:DEAD"]
        tokens += EFFECT_TOKENS
        assert len(tokens) < 256, "vocab must fit in uint8"

        self.itos = tokens
        self.stoi = {tok: i for i, tok in enumerate(tokens)}

        self.pad_id = self.stoi["<PAD>"]
        self.bos_id = self.stoi["<BOS>"]
        self.eos_id = self.stoi["<EOS>"]
        self.bar_id = self.stoi["<BAR>"]
        self.eob_id = self.stoi["<EOB>"]
        self.rest_id = self.stoi["REST"]
        self.role_ids = {t: self.stoi[t] for t in ROLE_TOKENS}
        self.dens_ids = {t: self.stoi[t] for t in DENS_TOKENS}
        self.style_ids = {t: self.stoi[t] for t in STYLE_TOKENS}
        self.control_ids = set(self.role_ids.values()) | set(self.dens_ids.values()) | set(self.style_ids.values())

        self.dur_ids = [self.stoi[t] for t in tokens if t.startswith("DUR:")]
        self.str_ids = [self.stoi[f"STR:{s}"] for s in range(1, 7)]
        self.fret_num_ids = [self.stoi[f"FRET:{f}"] for f in range(0, 25)]
        self.fret_num_set = set(self.fret_num_ids)
        self.fret_id_to_val = {self.stoi[f"FRET:{f}"]: f for f in range(0, 25)}
        self.tie_id = self.stoi["FRET:TIE"]
        self.dead_id = self.stoi["FRET:DEAD"]
        self.fx_ids = [self.stoi[t] for t in EFFECT_TOKENS]
        self.bend_ids = {self.stoi[t] for t in BEND_SHAPES}
        self.slide_ids = {self.stoi[f"FX:{s}"] for s in ("sl", "ss", "sib", "sia", "sou", "sod")}
        self.grace_ids = {self.stoi[f"GR:{d:+d}"] for d in GRACE_OFFSETS}
        self.dur_ticks_by_id = {
            tid: duration_ticks(*parse_duration_token(self.itos[tid]))
            for tid in self.dur_ids
        }
        self.dur_float_by_id = {tid: float(dt) for tid, dt in self.dur_ticks_by_id.items()}

        # Fast lookup tensor for vectorized transposition: [shift_idx, tok_id] -> new_tok_id
        self.fret_min_id = self.stoi["FRET:0"]
        self.fret_max_id = self.stoi["FRET:24"]

    def __len__(self) -> int:
        return len(self.itos)

    def transpose_token(self, tid: int, semitones: int) -> int:
        if self.fret_min_id <= tid <= self.fret_max_id:
            new_id = tid + semitones
            if not self.fret_min_id <= new_id <= self.fret_max_id:
                raise ValueError(f"transposed fret out of [0, 24]")
            return new_id
        return tid

    def transpose_tensor(self, tok_tensor: torch.Tensor, semitones: int) -> torch.Tensor:
        if semitones == 0:
            return tok_tensor
        out = tok_tensor.clone()
        mask = (out >= self.fret_min_id) & (out <= self.fret_max_id)
        out[mask] = (out[mask] + semitones).clamp(self.fret_min_id, self.fret_max_id)
        return out


# ---------------------------------------------------------------- encode / decode lead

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
    if n.accentuatedNote:
        fx.append("FX:ac")
    if n.heavyAccentuatedNote:
        fx.append("FX:hac")
    if e.slapEffect == gp.SlapEffect.tapping:
        fx.append("FX:tt")
    if n.trill is not None:
        fx.append("FX:tr")
    if e.tremoloBar is not None and e.tremoloBar.points:
        fx.append("FX:tbe")
    for s in n.slides:
        if s in tabtex.SLIDES:
            fx.append(f"FX:{tabtex.SLIDES[s]}")
            break
    if n.harmonic is not None:
        for tag, cls in (
            ("nh", gp.NaturalHarmonic),
            ("ah", gp.ArtificialHarmonic),
            ("ph", gp.PinchHarmonic),
            ("th", gp.TappedHarmonic),
        ):
            if isinstance(n.harmonic, cls):
                fx.append(f"FX:{tag}")
                break
    if n.tremoloPicking is not None:
        spd = n.tremoloPicking.duration.value
        fx.append("FX:tp8" if spd == 8 else ("FX:tp32" if spd == 32 else "FX:tp16"))
    if n.grace is not None and note.type == gp.NoteType.normal:
        diff = int(n.grace.fret) - int(note.value)
        if diff in GRACE_OFFSETS:
            fx.append(f"GR:{diff:+d}")
    if n.bend is not None and n.bend.points:
        fx.append(classify_bend(n.bend))
    return fx


def encode_lead_bars(track: gp.Track, vocab: LeadVocab, max_chord_notes: int = 4) -> list[list[int]]:
    """Convert a guitar Guitar Pro track into per-bar token-ID sequences."""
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
                dtok = duration_token(d.value, d.isDotted, 1)
            if dtok not in vocab.stoi:
                dtok = duration_token(min(64, max(1, d.value)), False, 1)
            toks.append(vocab.stoi[dtok])

            playable = [n for n in beat.notes if n.type != gp.NoteType.rest and 1 <= n.string <= 6]
            if not playable:
                toks.append(vocab.rest_id)
                continue
            seen_s = set()
            for note in sorted(playable, key=lambda n: n.string):
                if note.string in seen_s or len(seen_s) >= max_chord_notes:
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
                fret_num = int(f_raw) if f_raw.isdigit() else None
                tags: list[str] = []
                if dotted:
                    tags.append("d")
                if tup != 1:
                    tags.append(f"tu {tup}")
                while i < len(bar_toks) and (
                    vocab.itos[bar_toks[i]].startswith("FX:")
                    or vocab.itos[bar_toks[i]].startswith("BE:")
                    or vocab.itos[bar_toks[i]].startswith("GR:")
                ):
                    ftok = vocab.itos[bar_toks[i]]
                    i += 1
                    if ftok in BEND_SHAPES:
                        tags.append(BEND_SHAPES[ftok])
                    elif ftok.startswith("GR:"):
                        if fret_num is not None:
                            gf = max(0, min(24, fret_num + int(ftok[3:])))
                            tags.append(f"gr {gf}")
                    elif ftok == "FX:tp8":
                        tags.append("tp 8")
                    elif ftok == "FX:tp16":
                        tags.append("tp 16")
                    elif ftok == "FX:tp32":
                        tags.append("tp 32")
                    elif ftok == "FX:tr":
                        if fret_num is not None:
                            tags.append(f"tr {min(24, fret_num + 2)}")
                    elif ftok == "FX:tbe":
                        tags.append("tbe (0 0 6 -4 12 0)")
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


def infer_lead_tuning(backing_song: gp.Song) -> list[int]:
    six_string = [
        tuple(s.value for s in tr.strings)
        for tr in backing_song.tracks
        if len(tr.strings) == 6 and not tr.isPercussionTrack and 24 <= tr.channel.instrument <= 31
    ]
    if six_string:
        electric = [
            tuple(s.value for s in tr.strings)
            for tr in backing_song.tracks
            if len(tr.strings) == 6 and not tr.isPercussionTrack and 29 <= tr.channel.instrument <= 30
        ]
        pool = electric or six_string
        return list(Counter(pool).most_common(1)[0][0])
    return list(tabtex.STANDARD_TUNING)


def build_lead_tex(
    backing_song: gp.Song,
    bars: list[list[int]],
    vocab: LeadVocab,
    track_name: str = "Generated Lead",
    instrument: int = 30,
    tuning: list[int] | None = None,
) -> tuple[str, dict]:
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


# ---------------------------------------------------------------- backing features

BACKING_SLOTS = 4
SLOT_FEAT_DIM = 12 + 12 + 3  # 27
SLOT_FLAT_DIM = BACKING_SLOTS * SLOT_FEAT_DIM  # 108
BAR_FEAT_DIM = SLOT_FLAT_DIM + 12 + 12 + 2 + 6  # 140


def extract_backing_features_from_tracks(
    measure_headers: list[gp.MeasureHeader],
    backing_tracks: list[gp.Track],
    tempo: int,
    chroma_shift: int = 0,
    window: slice | None = None,
) -> torch.Tensor:
    """Compute tuning-aware [n_bars, BAR_FEAT_DIM] features from selected backing tracks.

    Note: `bar_feats[:, :108].view(n_bars, 4, 27)` equals the per-slot feature tensor.
    """
    headers = measure_headers[window] if window is not None else measure_headers
    n_bars = len(headers)
    slot_chroma = torch.zeros(n_bars, BACKING_SLOTS, 12)
    slot_bass = torch.zeros(n_bars, BACKING_SLOTS, 12)
    slot_onsets = torch.zeros(n_bars, BACKING_SLOTS)
    slot_pitch_sum = torch.zeros(n_bars, BACKING_SLOTS)
    slot_pitch_wt = torch.zeros(n_bars, BACKING_SLOTS)
    slot_active = torch.zeros(n_bars, BACKING_SLOTS)

    for tr in backing_tracks:
        if tr.isPercussionTrack or not tr.strings:
            continue
        tuning = {s.number: s.value for s in tr.strings}
        is_bass = (32 <= tr.channel.instrument <= 39) or len(tr.strings) <= 5
        measures = tr.measures[window] if window is not None else tr.measures
        for bi, (header, meas) in enumerate(zip(headers, measures)):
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

    bar_chroma = slot_chroma.sum(dim=1)
    bar_bass = slot_bass.sum(dim=1)
    bar_chroma = bar_chroma / bar_chroma.sum(dim=-1, keepdim=True).clamp(min=1e-6)
    bar_bass = bar_bass / bar_bass.sum(dim=-1, keepdim=True).clamp(min=1e-6)

    slot_chroma_n = slot_chroma / slot_chroma.sum(dim=-1, keepdim=True).clamp(min=1e-6)
    slot_bass_n = slot_bass / slot_bass.sum(dim=-1, keepdim=True).clamp(min=1e-6)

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

    prev_diff = torch.zeros(n_bars, 1)
    next_diff = torch.zeros(n_bars, 1)
    if n_bars > 1:
        diff = (bar_chroma[1:] - bar_chroma[:-1]).abs().sum(dim=-1, keepdim=True) * 0.5
        prev_diff[1:] = diff
        next_diff[:-1] = diff

    tempo_f = float(tempo or 120)
    bar_globals = torch.zeros(n_bars, 6)
    for bi, h in enumerate(headers):
        bar_globals[bi, 0] = math.log(max(tempo_f, 30.0) / 120.0)
        bar_globals[bi, 1] = h.timeSignature.numerator / 4.0
        bar_globals[bi, 2] = h.timeSignature.denominator.value / 4.0
        bar_globals[bi, 3] = bi / max(1, n_bars - 1)
        bar_globals[bi, 4] = 1.0 if bi == 0 else 0.0
        bar_globals[bi, 5] = 1.0 if bi == n_bars - 1 else 0.0

    return torch.cat(
        [slot_feats.reshape(n_bars, SLOT_FLAT_DIM), bar_chroma, bar_bass, prev_diff, next_diff, bar_globals],
        dim=-1,
    )


def extract_backing_features(backing_song: gp.Song, chroma_shift: int = 0) -> torch.Tensor:
    return extract_backing_features_from_tracks(
        backing_song.measureHeaders, backing_song.tracks, backing_song.tempo, chroma_shift=chroma_shift
    )


def slots_from_bar_feats(bar_feats: torch.Tensor) -> torch.Tensor:
    """View [..., N_bars, BAR_FEAT_DIM] -> [..., N_bars, 4, SLOT_FEAT_DIM]."""
    return bar_feats[..., :SLOT_FLAT_DIM].reshape(*bar_feats.shape[:-1], BACKING_SLOTS, SLOT_FEAT_DIM)


def transpose_bar_feats(bar_feats: torch.Tensor, semitones: int) -> torch.Tensor:
    """Circularly shift all 12-dim chroma & bass-chroma slices by `semitones`."""
    if semitones % 12 == 0:
        return bar_feats
    shift = semitones % 12
    bf = bar_feats.clone()
    sf = bf[..., :SLOT_FLAT_DIM].reshape(*bf.shape[:-1], BACKING_SLOTS, SLOT_FEAT_DIM)
    sf[..., :12] = torch.roll(sf[..., :12], shifts=shift, dims=-1)
    sf[..., 12:24] = torch.roll(sf[..., 12:24], shifts=shift, dims=-1)
    bf[..., :SLOT_FLAT_DIM] = sf.reshape(*bf.shape[:-1], SLOT_FLAT_DIM)
    bf[..., SLOT_FLAT_DIM:SLOT_FLAT_DIM + 12] = torch.roll(
        bf[..., SLOT_FLAT_DIM:SLOT_FLAT_DIM + 12], shifts=shift, dims=-1
    )
    bf[..., SLOT_FLAT_DIM + 12:SLOT_FLAT_DIM + 24] = torch.roll(
        bf[..., SLOT_FLAT_DIM + 12:SLOT_FLAT_DIM + 24], shifts=shift, dims=-1
    )
    return bf


def zero_harmonic_backing(bar_feats: torch.Tensor) -> torch.Tensor:
    """Zero out backing harmonic/density channels while preserving tempo/meter/position."""
    out = bar_feats.clone()
    out[..., :SLOT_FLAT_DIM + 26] = 0.0
    return out


# ---------------------------------------------------------------- alignment & verification

def classify_window_controls(
    bars: list[list[int]],
    vocab: LeadVocab,
    style: str = "<STYLE:OTHER>",
    force_role: str | None = None,
) -> list[int]:
    """Compute [role_id, dens_id, style_id] control prefix from a window's actual target bars."""
    n_bars = max(1, len(bars))
    dur1_id = vocab.stoi["DUR:1"]
    dur_set = set(vocab.dur_ids)
    str_set = set(vocab.str_ids)
    fx_expr = vocab.bend_ids | vocab.slide_ids | {vocab.stoi["FX:v"], vocab.stoi["FX:h"], vocab.stoi["FX:tt"]}

    whole_rests = 0
    non_rest_beats = 0
    single_note_beats = 0
    total_notes = 0
    expr_count = 0
    frets_seen: set[int] = set()
    durs_seen: set[int] = set()
    strings_high = 0
    bar_sigs: list[tuple[int, ...]] = []

    for b in bars:
        bar_sigs.append(tuple(b))
        if len(b) >= 3 and b[1] == dur1_id and b[2] == vocab.rest_id:
            whole_rests += 1
            continue
        cur_beat_notes = 0
        for tid in b:
            if tid in dur_set:
                if cur_beat_notes > 0:
                    non_rest_beats += 1
                    if cur_beat_notes == 1:
                        single_note_beats += 1
                cur_beat_notes = 0
                durs_seen.add(tid)
            elif tid in str_set:
                cur_beat_notes += 1
                total_notes += 1
                if tid <= vocab.stoi["STR:3"]:
                    strings_high += 1
            elif vocab.fret_min_id <= tid <= vocab.fret_max_id:
                frets_seen.add(tid - vocab.fret_min_id)
            elif tid in fx_expr:
                expr_count += 1
        if cur_beat_notes > 0:
            non_rest_beats += 1
            if cur_beat_notes == 1:
                single_note_beats += 1

    rest_frac = whole_rests / n_bars
    single_ratio = single_note_beats / max(1, non_rest_beats)
    notes_per_bar = total_notes / n_bars
    high_ratio = strings_high / max(1, total_notes)
    unique_bar_ratio = len(set(bar_sigs)) / n_bars

    if force_role is not None:
        role_tok = force_role
    elif rest_frac >= 0.40 or total_notes < 4:
        role_tok = "<ROLE:REST>"
    elif single_ratio < 0.65:
        role_tok = "<ROLE:CHORDS>"
    elif (
        single_ratio >= 0.78
        and rest_frac < 0.20
        and len(frets_seen) >= 5
        and len(durs_seen) >= 2
        and unique_bar_ratio >= 0.60
        and (high_ratio >= 0.50 or expr_count >= 2)
    ):
        role_tok = "<ROLE:SOLO>"
    elif unique_bar_ratio >= 0.55 and high_ratio >= 0.45:
        role_tok = "<ROLE:MELODY>"
    else:
        role_tok = "<ROLE:RIFF>"

    if notes_per_bar < 5.5:
        dens_tok = "<DENS:SLOW>"
    elif notes_per_bar < 11.5:
        dens_tok = "<DENS:MED>"
    else:
        dens_tok = "<DENS:FAST>"

    style_tok = style if style in vocab.style_ids else "<STYLE:OTHER>"
    return [vocab.role_ids[role_tok], vocab.dens_ids[dens_tok], vocab.style_ids[style_tok]]


def build_token_alignment(
    bars: list[list[int]],
    bar_lengths: list[float] | list[Fraction],
    vocab: LeadVocab,
    prefix_tokens: list[int] | None = None,
) -> tuple[list[int], list[int], list[int], list[list[float]]]:
    """Flatten per-bar tokens with BOS + optional control prefix + EOS and bar/slot/progress metadata."""
    tokens = [vocab.bos_id]
    bar_ids = [0]
    slot_ids = [0]
    prog_feats = [[0.0, 1.0, 0.0]]

    if prefix_tokens:
        for pt in prefix_tokens:
            tokens.append(pt)
            bar_ids.append(0)
            slot_ids.append(0)
            prog_feats.append([0.0, 1.0, 0.0])

    for bi, (bar_toks, bar_len_raw) in enumerate(zip(bars, bar_lengths)):
        bar_len = float(bar_len_raw) or 3840.0
        elapsed = 0.0
        for tid in bar_toks:
            frac = min(1.0, elapsed / bar_len)
            rem = max(0.0, 1.0 - frac)
            slot = min(BACKING_SLOTS - 1, int(BACKING_SLOTS * frac))
            at_end = 1.0 if elapsed >= bar_len - 1e-3 else 0.0

            tokens.append(tid)
            bar_ids.append(bi)
            slot_ids.append(slot)
            prog_feats.append([frac, rem, at_end])

            dt = vocab.dur_float_by_id.get(tid)
            if dt is not None:
                elapsed += dt

    tokens.append(vocab.eos_id)
    bar_ids.append(max(0, len(bars) - 1))
    slot_ids.append(BACKING_SLOTS - 1)
    prog_feats.append([1.0, 0.0, 1.0])
    return tokens, bar_ids, slot_ids, prog_feats


def pack_bars(bars: list[list[int]]) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack per-bar token lists into compact (uint8 flat tokens, int32 bar_offsets)."""
    offsets = [0]
    flat: list[int] = []
    for bar in bars:
        flat.extend(bar)
        offsets.append(len(flat))
    return torch.tensor(flat, dtype=torch.uint8), torch.tensor(offsets, dtype=torch.int32)


def unpack_bars(flat: torch.Tensor, offsets: torch.Tensor, start: int = 0, end: int | None = None) -> list[list[int]]:
    n = len(offsets) - 1
    end = n if end is None else min(n, end)
    flat_list = flat.tolist()
    off_list = offsets.tolist()
    return [flat_list[off_list[i]:off_list[i + 1]] for i in range(start, end)]


def valid_shift_bounds(bars: list[list[int]], vocab: LeadVocab, max_shift: int = 4) -> tuple[int, int]:
    lo_fret, hi_fret = 25, -1
    fmin, fmax = vocab.fret_min_id, vocab.fret_max_id
    for bar in bars:
        for tid in bar:
            if fmin <= tid <= fmax:
                f = tid - fmin
                if f < lo_fret:
                    lo_fret = f
                if f > hi_fret:
                    hi_fret = f
    if hi_fret < 0:
        return 0, 0
    return max(-max_shift, -lo_fret), min(max_shift, 24 - hi_fret)


def evaluate_generated_lead(
    lead_tex: str,
    backing_song: gp.Song,
    syntax_issues: int,
    reference_lead: gp.Song | None = None,
) -> dict:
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

    tuning = {s.number: s.value for s in lead_tr.strings}
    total_notes = rest_beats = total_beats = bends = vibratos = slides = hammers = 0
    out_of_range_frets = out_of_range_strings = dangling_ties = impossible_stretches = 0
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
        report["reference_notes"] = sum(len(b.notes) for m in ref_tr.measures for b in m.voices[0].beats)
        report["reference_bends"] = sum(
            1 for m in ref_tr.measures for b in m.voices[0].beats
            for n in b.notes if n.effect.bend and n.effect.bend.points
        )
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

    backing_text = tabtex.encode(backing)
    lead_lines = lead_tex.splitlines()
    track_start = next(i for i, line in enumerate(lead_lines) if line.startswith("\\track "))
    lead_track_block = "\n".join(lead_lines[track_start:])

    backing_lines = backing_text.splitlines()
    b_track_start = next(i for i, line in enumerate(backing_lines) if line.startswith("\\track "))
    header_block = "\n".join(backing_lines[:b_track_start])
    backing_tracks_block = "\n".join(backing_lines[b_track_start:])
    combined_tex = header_block + "\n" + lead_track_block + "\n" + backing_tracks_block + "\n"

    combined_song = tabtex.decode(combined_tex)
    combined_song.tracks[0].channel.volume = 15
    for tr in combined_song.tracks[1:]:
        tr.channel.volume = 11

    buf = BytesIO()
    gp.write(combined_song, buf, version=(5, 1, 0))
    binary = buf.getvalue()
    reopened = gp.parse(BytesIO(binary))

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


def transpose_song_copy(song: gp.Song, semitones: int) -> gp.Song:
    shifted = copy(song)
    shifted.tracks = []
    for tr in song.tracks:
        t = copy(tr)
        t.strings = [gp.GuitarString(s.number, s.value + semitones) for s in tr.strings]
        shifted.tracks.append(t)
    return shifted
