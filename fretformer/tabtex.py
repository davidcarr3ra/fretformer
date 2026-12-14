#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = ["PyGuitarPro>=0.9"]
# ///
"""Convert Guitar Pro 3/4/5 files to training text and back.

The text is a superset of the alphaTex dialect used by the Hugging Face
`vldsavelyev/guitar_tab` dataset, so a model pretrained on that corpus can be
fine-tuned on this output, and text in either dialect decodes to Guitar Pro.

    uv run tabtex.py encode song.gp5 song.tex
    uv run tabtex.py decode song.tex song.gp5
    uv run tabtex.py convert-all data/raw data/tex
    uv run tabtex.py check data/raw          # round-trip test

Layout
    \\title "..."            song header, ends with a line holding "."
    \\artist "..."
    \\tempo 120
    .
    \\track "Lead Guitar"    one block per track
    \\instrument 30          MIDI program, or "percussion"
    \\tuning E5 B4 G4 D4 A3 E3
    \\frets 24
    \\capo 2                 only when non-zero
    \\ts 4 4 :8 5.3{h} (7.2 7.3).4 r | ...   measures, separated by "|"

Measure prefixes, each written only when it applies:
    \\ro  repeat open        \\rc N  repeat close, N times   \\ae N  alternate ending
    \\ts N D  time signature (on change)    \\tempo N  tempo change
    \\section "Solo"  section marker        :N  default note value from here on

Beats are `fret.string`, a chord `(n n n)`, or a rest `r`, with an optional
`.N` note value. A fret of `-` is a tie and `x` is a dead note. Effects sit in
braces after each note; beat-level ones are repeated on every note of a chord.

    Shared with the dataset: d dotted, tu N tuplet, v vibrato, h hammer/pull,
        tr trill, pm palm mute, nh ah th ph sh harmonics, be (pos val ...) bend,
        st staccato, lr let ring, g ghost, f fade in
    Added here: sl ss sib sia sou sod slides, ac hac accents, tp N tremolo
        picking, gr F grace note, tt tap, s slap, p pop, tbe (pos val ...)
        whammy bar, su sd pick stroke, bu bd brush stroke, nr string-level rest

Not kept: second voices (the first voice with content is used), dynamics,
fingerings, key signatures, lyrics, chord diagrams.
"""
import argparse
import io
import re
import sys
from pathlib import Path

import guitarpro as gp

NOTES = ["C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"]
STANDARD_TUNING = [64, 59, 55, 50, 45, 40]
SLIDES = {
    gp.SlideType.legatoSlideTo: "sl",
    gp.SlideType.shiftSlideTo: "ss",
    gp.SlideType.intoFromBelow: "sib",
    gp.SlideType.intoFromAbove: "sia",
    gp.SlideType.outUpwards: "sou",
    gp.SlideType.outDownwards: "sod",
}
HARMONICS = {
    "nh": gp.NaturalHarmonic,
    "ah": gp.ArtificialHarmonic,
    "th": gp.TappedHarmonic,
    "ph": gp.PinchHarmonic,
    "sh": gp.SemiHarmonic,
}
SLAPS = {
    gp.SlapEffect.tapping: "tt",
    gp.SlapEffect.slapping: "s",
    gp.SlapEffect.popping: "p",
}
STROKES = {gp.BeatStrokeDirection.up: "u", gp.BeatStrokeDirection.down: "d"}
TUPLETS = dict(gp.Tuplet.supportedTuplets)
TRACK_KEYS = ("track", "instrument", "tuning", "frets", "capo")
MEASURE_ARGS = {"ro": 0, "rc": 1, "ae": 1, "ts": 2, "tempo": 1, "section": 1}
_INV = lambda d: {v: k for k, v in d.items()}


# ---------------------------------------------------------------- encode

def _clean(text):
    return re.sub(r"\s+", " ", re.sub(r'["\\|{}()]', " ", text or "")).strip()


def _points(bend):
    return "(" + " ".join(f"{p.position} {p.value}" for p in bend.points) + ")"


def _tags(beat, note=None):
    """Effect tags for one note, or for a rest when note is None."""
    e, d, t = beat.effect, beat.duration, []
    if d.isDotted:
        t.append("d")
    if note is not None:
        n = note.effect
        if note.type == gp.NoteType.rest:
            t.append("nr")
        if n.vibrato or e.vibrato:
            t.append("v")
        if n.hammer:
            t.append("h")
        if n.trill is not None:
            t.append(f"tr {n.trill.fret}")
        if n.palmMute:
            t.append("pm")
        for tag, cls in HARMONICS.items():
            if isinstance(n.harmonic, cls):
                fret = getattr(n.harmonic, "fret", None)
                t.append(f"{tag} {fret}" if fret is not None else tag)
        if n.bend is not None and n.bend.points:
            t.append("be " + _points(n.bend))
        if n.staccato:
            t.append("st")
        if n.letRing:
            t.append("lr")
        if n.ghostNote:
            t.append("g")
        if e.fadeIn:
            t.append("f")
    if d.tuplet.enters != 1:
        t.append(f"tu {d.tuplet.enters}")
    if note is not None:
        if n.accentuatedNote:
            t.append("ac")
        if n.heavyAccentuatedNote:
            t.append("hac")
        t.extend(SLIDES[s] for s in n.slides if s in SLIDES)
        if n.tremoloPicking is not None:
            t.append(f"tp {n.tremoloPicking.duration.value}")
        if n.grace is not None:
            t.append(f"gr {n.grace.fret}")
        if e.slapEffect in SLAPS:
            t.append(SLAPS[e.slapEffect])
        if e.tremoloBar is not None and e.tremoloBar.points:
            t.append("tbe " + _points(e.tremoloBar))
        if e.pickStroke in STROKES:
            t.append("s" + STROKES[e.pickStroke])
        if e.stroke.direction in STROKES:
            t.append("b" + STROKES[e.stroke.direction])
    return "{" + " ".join(t) + "}" if t else ""


def _note(beat, note):
    head = {gp.NoteType.tie: "-", gp.NoteType.dead: "x"}.get(note.type, note.value)
    return f"{head}.{note.string}{_tags(beat, note)}"


def _measure_prefixes(song):
    tempos = {}
    for track in song.tracks:
        for i, measure in enumerate(track.measures):
            for voice in measure.voices:
                for beat in voice.beats:
                    change = beat.effect.mixTableChange
                    if change is not None and change.tempo is not None:
                        tempos.setdefault(i, change.tempo.value)
    out, ts, tempo = [], None, song.tempo
    for i, h in enumerate(song.measureHeaders):
        p = []
        if h.isRepeatOpen:
            p.append("\\ro")
        if h.repeatClose > 0:
            p.append(f"\\rc {h.repeatClose}")
        if h.repeatAlternative:
            p.append(f"\\ae {h.repeatAlternative}")
        now = (h.timeSignature.numerator, h.timeSignature.denominator.value)
        if now != ts:
            ts = now
            p.append(f"\\ts {ts[0]} {ts[1]}")
        if i in tempos and tempos[i] != tempo:
            tempo = tempos[i]
            p.append(f"\\tempo {tempo}")
        if h.marker is not None and _clean(h.marker.title):
            p.append(f'\\section "{_clean(h.marker.title)}"')
        out.append(p)
    return out


def _track_body(track, prefixes):
    measures, cur = [], None
    for measure, prefix in zip(track.measures, prefixes):
        parts = list(prefix)
        beats = next(
            (v.beats for v in measure.voices
             if any(b.status != gp.BeatStatus.empty for b in v.beats)),
            [],
        )
        items = []
        for beat in beats:
            if not beat.notes:
                items.append((beat.duration.value, "r" + _tags(beat)))
            elif len(beat.notes) == 1:
                items.append((beat.duration.value, _note(beat, beat.notes[0])))
            else:
                chord = " ".join(_note(beat, n) for n in beat.notes)
                items.append((beat.duration.value, f"({chord})"))
        if not items:
            items = [(1, "r")]
        if items[0][0] != cur:
            cur = items[0][0]
            parts.append(f":{cur}")
        parts.extend(s if v == cur else f"{s}.{v}" for v, s in items)
        measures.append(" ".join(parts))
    return " | \n".join(measures)


def encode(song, drums=False, *, prefixes=None):
    """Encode a score, optionally using measure directives from its source score."""
    lines = [f'\\title "{_clean(song.title)}"']
    if _clean(song.artist):
        lines.append(f'\\artist "{_clean(song.artist)}"')
    lines += [f"\\tempo {song.tempo}", "."]
    if prefixes is None:
        prefixes = _measure_prefixes(song)
    for track in song.tracks:
        if track.isPercussionTrack and not drums:
            continue
        lines.append(f'\\track "{_clean(track.name)}"')
        program = "percussion" if track.isPercussionTrack else track.channel.instrument
        lines.append(f"\\instrument {program}")
        if track.strings:
            tuning = " ".join(f"{NOTES[s.value % 12]}{s.value // 12}" for s in track.strings)
            lines.append(f"\\tuning {tuning}")
        lines.append(f"\\frets {track.fretCount}")
        if track.offset:
            lines.append(f"\\capo {track.offset}")
        lines.append(_track_body(track, prefixes))
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- decode

def _split(text):
    """Split on whitespace that is outside (), {} and quotes."""
    out, buf, depth, quoted = [], "", 0, False
    for ch in text:
        if ch == '"':
            quoted = not quoted
        elif not quoted and ch in "({":
            depth += 1
        elif not quoted and ch in ")}":
            depth = max(0, depth - 1)
        if ch.isspace() and depth == 0 and not quoted:
            if buf:
                out.append(buf)
            buf = ""
        else:
            buf += ch
    if buf:
        out.append(buf)
    return out


_NOTE = re.compile(r"(r|-|x|\d+)(?:\.(\d+))?(\{.*\})?(?:\.(\d+))?", re.S)
_CHORD = re.compile(r"\((.*)\)(?:\.(\d+))?", re.S)


def _parse_measure(text):
    """-> (prefix dict, [beat]) where beat = (note value or None, [(head, string, tags)])."""
    prefix, beats, tokens, i = {}, [], _split(text), 0
    while i < len(tokens):
        tok = tokens[i]
        i += 1
        if tok.startswith("\\"):
            key = tok[1:]
            n = MEASURE_ARGS.get(key, 0)
            prefix[key] = [a.strip('"') for a in tokens[i:i + n]]
            i += n
        elif tok.startswith(":"):
            if tok[1:].isdigit():
                beats.append((int(tok[1:]), None))
        elif m := _CHORD.fullmatch(tok):
            notes = [_NOTE.fullmatch(n) for n in _split(m.group(1))]
            notes = [(n.group(1), n.group(2), n.group(3) or "") for n in notes if n and n.group(2)]
            if notes:
                beats.append((int(m.group(2)) if m.group(2) else None, notes))
        elif m := _NOTE.fullmatch(tok):
            head, string, tags, value = m.groups()
            if head == "r":
                value = value or string
                beats.append((int(value) if value else None, [("r", None, tags or "")]))
            elif string:
                beats.append((int(value) if value else None, [(head, string, tags or "")]))
    return prefix, beats


def _bend(kind, tokens, i):
    group = tokens[i + 1] if i + 1 < len(tokens) else ""
    if not group.startswith("("):
        return None
    nums = [int(x) for x in re.findall(r"-?\d+", group)]
    if kind == "b":  # evenly spaced values, as in stock alphaTex
        step = gp.BendEffect.maxPosition // max(1, len(nums) - 1)
        pairs = [(k * step, v) for k, v in enumerate(nums)]
    else:
        pairs = list(zip(nums[::2], nums[1::2]))
    if not pairs:
        return None
    return gp.BendEffect(
        type=gp.BendType.bend,
        value=max(v for _, v in pairs),
        points=[gp.BendPoint(position=p, value=v) for p, v in pairs],
    )


def _apply_tags(tags, beat, note):
    tokens = re.findall(r"\([^)]*\)|[^\s(){}]+", tags)
    slides, slaps = _INV(SLIDES), _INV(SLAPS)
    i = 0
    while i < len(tokens):
        t = tokens[i]
        nxt = tokens[i + 1] if i + 1 < len(tokens) else ""
        arg = int(nxt) if nxt.lstrip("-").isdigit() else None
        e, n = beat.effect, note.effect if note is not None else None
        if t == "d":
            beat.duration.isDotted = True
        elif t == "tu" and arg:
            times = TUPLETS.get(arg) or 1 << (arg.bit_length() - 1)
            beat.duration.tuplet = gp.Tuplet(arg, times)
        elif t == "f":
            e.fadeIn = True
        elif t in slaps:
            e.slapEffect = slaps[t]
        elif t == "tbe":
            bar = _bend("be", tokens, i)
            if bar:
                bar.type = gp.BendType.dip
                e.tremoloBar = bar
        elif t in ("su", "sd"):
            e.pickStroke = _INV(STROKES)[t[1]]
        elif t in ("bu", "bd"):
            e.stroke = gp.BeatStroke(direction=_INV(STROKES)[t[1]], value=8)
        elif n is None:
            pass
        elif t == "nr":
            note.type = gp.NoteType.rest
        elif t == "v":
            n.vibrato = True
        elif t == "h":
            n.hammer = True
        elif t == "pm":
            n.palmMute = True
        elif t == "st":
            n.staccato = True
        elif t == "lr":
            n.letRing = True
        elif t == "g":
            n.ghostNote = True
        elif t == "ac":
            n.accentuatedNote = True
        elif t == "hac":
            n.heavyAccentuatedNote = True
        elif t == "tr":
            # GP only stores 16th, 32nd or 64th trills; the speed is not kept in text
            n.trill = gp.TrillEffect(fret=arg if arg is not None else note.value + 1,
                                     duration=gp.Duration(value=16))
        elif t == "th":
            n.harmonic = gp.TappedHarmonic(fret=arg if arg is not None else note.value + 12)
        elif t in HARMONICS:
            n.harmonic = HARMONICS[t]()
        elif t in ("be", "b"):
            bend = _bend(t, tokens, i)
            if bend:
                n.bend = bend
        elif t in slides:
            n.slides.append(slides[t])
        elif t == "tp" and arg:
            speed = arg if arg in (8, 16, 32) else 16  # the only values GP can store
            n.tremoloPicking = gp.TremoloPickingEffect(duration=gp.Duration(value=speed))
        elif t == "gr" and arg is not None:
            n.grace = gp.GraceEffect(fret=arg)
        i += 1


def _parse_tuning(text):
    values = []
    for name in text.split():
        m = re.fullmatch(r"([A-G]b?)(\d+)", name)
        if m and m.group(1) in NOTES:
            values.append(int(m.group(2)) * 12 + NOTES.index(m.group(1)))
    return values or STANDARD_TUNING


def decode(text):
    """Text -> Guitar Pro song. Tokens that do not parse are skipped."""
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    song = gp.Song()
    song.tracks, song.measureHeaders = [], []

    tracks = []  # each: {"meta": {...}, "body": [str]}
    for line in lines:
        m = re.match(r"\\(\w+)\s*(.*)", line)
        key, value = (m.group(1), m.group(2).strip().strip('"')) if m else (None, None)
        if line == ".":
            continue
        if key == "track":
            tracks.append({"meta": {"track": value}, "body": []})
        elif tracks and key in TRACK_KEYS and not tracks[-1]["body"]:
            tracks[-1]["meta"][key] = value
        elif tracks:
            tracks[-1]["body"].append(line)
        elif key in ("title", "artist", "subtitle", "album"):
            setattr(song, key, value)
        elif key == "tempo" and value.isdigit():
            song.tempo = int(value)
    if not tracks:
        raise ValueError("no \\track found")

    for t in tracks:
        body = " ".join(t["body"])
        t["measures"] = [_parse_measure(m) for m in body.split("|") if m.strip()]
    count = max(len(t["measures"]) for t in tracks)
    if count == 0:
        raise ValueError("no measures found")

    ts, start, tempos = (4, 4), 960, {}
    for i in range(count):
        merged = {}
        for t in tracks:
            if i < len(t["measures"]):
                for k, v in t["measures"][i][0].items():
                    merged.setdefault(k, v)
        try:
            if "ts" in merged:
                num, den = int(merged["ts"][0]), int(merged["ts"][1])
                if num > 0 and den in (1, 2, 4, 8, 16, 32, 64):
                    ts = (num, den)
            header = gp.MeasureHeader(number=i + 1, start=start)
            header.timeSignature = gp.TimeSignature(ts[0], gp.Duration(value=ts[1]))
            header.isRepeatOpen = "ro" in merged
            if "rc" in merged:
                header.repeatClose = int(merged["rc"][0])
            if "ae" in merged:
                header.repeatAlternative = int(merged["ae"][0])
            if "section" in merged and merged["section"]:
                header.marker = gp.Marker(title=merged["section"][0])
            if "tempo" in merged:
                tempos[i] = int(merged["tempo"][0])
        except (ValueError, IndexError):
            pass
        song.measureHeaders.append(header)
        start += ts[0] * 3840 // ts[1]

    channel = 0
    for number, t in enumerate(tracks, 1):
        meta = t["meta"]
        drums = meta.get("instrument") == "percussion"
        if drums:
            midi = gp.MidiChannel(channel=9, effectChannel=9, instrument=0)
        else:
            channel += 2 if channel == 8 else 0  # 9 is reserved for percussion
            program = int(meta["instrument"]) if meta.get("instrument", "").isdigit() else 25
            midi = gp.MidiChannel(channel=channel % 64, effectChannel=(channel + 1) % 64,
                                  instrument=program)
            channel += 2
        track = gp.Track(song, number=number, name=meta.get("track") or f"Track {number}",
                         channel=midi, isPercussionTrack=drums)
        track.strings = [gp.GuitarString(k, v)
                         for k, v in enumerate(_parse_tuning(meta.get("tuning", "")), 1)]
        if meta.get("frets", "").isdigit():
            track.fretCount = int(meta["frets"])
        if meta.get("capo", "").isdigit():
            track.offset = int(meta["capo"])
        track.measures = []
        cur, last_fret = 4, {}
        for i, header in enumerate(song.measureHeaders):
            measure = gp.Measure(track, header)
            voice = measure.voices[0]
            for value, notes in (t["measures"][i][1] if i < len(t["measures"]) else []):
                if notes is None:
                    cur = value
                    continue
                beat = gp.Beat(voice, duration=gp.Duration(value=value or cur))
                rest = notes[0][0] == "r"
                beat.status = gp.BeatStatus.rest if rest else gp.BeatStatus.normal
                for head, string, tags in notes:
                    if rest:
                        _apply_tags(tags, beat, None)
                        continue
                    string = int(string)
                    note = gp.Note(beat, string=string, type=gp.NoteType.normal)
                    if head == "-":
                        note.type, note.value = gp.NoteType.tie, last_fret.get(string, 0)
                    elif head == "x":
                        note.type = gp.NoteType.dead
                    else:
                        note.value = last_fret[string] = int(head)
                    _apply_tags(tags, beat, note)
                    beat.notes.append(note)
                voice.beats.append(beat)
            if not voice.beats:
                voice.beats.append(gp.Beat(voice, duration=gp.Duration(value=1),
                                           status=gp.BeatStatus.rest))
            if i in tempos and number == 1:
                voice.beats[0].effect.mixTableChange = gp.MixTableChange(
                    tempo=gp.MixTableItem(value=tempos[i], allTracks=True), hideTempo=False)
            track.measures.append(measure)
        song.tracks.append(track)
    return song


# ---------------------------------------------------------------- cli

GP_SUFFIXES = (".gp3", ".gp4", ".gp5")


def roundtrip(path):
    """Encode, decode, write GP5, re-read, encode again. -> (first, second)."""
    first = encode(gp.parse(str(path)), drums=True)
    buf = io.BytesIO()
    gp.write(decode(first), buf, version=(5, 1, 0))
    buf.seek(0)
    return first, encode(gp.parse(buf), drums=True)


def main():
    ap = argparse.ArgumentParser(description="Guitar Pro <-> training text")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("encode", help="Guitar Pro file -> text")
    p.add_argument("src", type=Path)
    p.add_argument("dst", type=Path, nargs="?")
    p.add_argument("--drums", action="store_true", help="keep percussion tracks")
    p = sub.add_parser("decode", help="text -> GP5 file")
    p.add_argument("src", type=Path)
    p.add_argument("dst", type=Path)
    p = sub.add_parser("convert-all", help="convert every GP3/4/5 file under a folder")
    p.add_argument("src", type=Path)
    p.add_argument("dst", type=Path)
    p.add_argument("--drums", action="store_true")
    p = sub.add_parser("check", help="round-trip every GP3/4/5 file under a folder")
    p.add_argument("src", type=Path)
    args = ap.parse_args()

    if args.cmd == "encode":
        text = encode(gp.parse(str(args.src)), drums=args.drums)
        args.dst.write_text(text) if args.dst else sys.stdout.write(text)
    elif args.cmd == "decode":
        gp.write(decode(args.src.read_text()), str(args.dst), version=(5, 1, 0))
    else:
        files = sorted(p for p in args.src.rglob("*") if p.suffix.lower() in GP_SUFFIXES)
        other = sum(1 for p in args.src.rglob("*.gp*") if p.suffix.lower() not in GP_SUFFIXES)
        ok, bad = 0, []
        for path in files:
            try:
                if args.cmd == "check":
                    first, second = roundtrip(path)
                    if first != second:
                        raise ValueError("round trip differs")
                else:
                    out = args.dst / path.relative_to(args.src).with_suffix(".tex")
                    out.parent.mkdir(parents=True, exist_ok=True)
                    out.write_text(encode(gp.parse(str(path)), drums=args.drums))
                ok += 1
            except Exception as e:  # corrupt files raise many different errors
                bad.append(f"{path}\t{type(e).__name__}: {e}")
        print(f"{ok} ok, {len(bad)} failed, {other} skipped (unsupported format)")
        for line in bad:
            print("  " + line)
        if args.cmd == "convert-all" and bad:
            (args.dst / "_failed.txt").write_text("\n".join(bad) + "\n")


if __name__ == "__main__":
    main()
