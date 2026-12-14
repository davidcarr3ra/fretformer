#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = ["PyGuitarPro>=0.9"]
# ///
"""Export and verify aligned backing/lead excerpts from Guitar Pro files."""

import argparse
from copy import copy
from io import BytesIO
import json
from pathlib import Path
import re
import sys

import guitarpro as gp

if __package__:
    from . import tabtex
else:
    import tabtex


SOLO_MARKER = re.compile(r"^(?:guitar[\s-]+)?solos?\b", re.IGNORECASE)
PERFORMER_MARKER = re.compile(
    r"^(syn(?:yster)?(?: gates)?|zacky(?: vengeance)?)(?:['’]s)?[\s-]+solo\b",
    re.IGNORECASE,
)
RHYTHM_NAME = re.compile(r"\b(?:rhythm|rhy)\b", re.IGNORECASE)
LEAD_NAME = re.compile(r"\b(?:lead|solo)\b", re.IGNORECASE)


def heard_notes(track, window):
    for measure in track.measures[window]:
        for voice in measure.voices:
            for beat in voice.beats:
                yield from beat.notes


def note_events(track):
    first = track.measures[0].number
    for measure in track.measures:
        for voice_index, voice in enumerate(measure.voices):
            for beat in voice.beats:
                for note in beat.notes:
                    fret = None if note.type == gp.NoteType.dead else note.value
                    yield (
                        measure.number - first, voice_index, beat.start - measure.header.start,
                        beat.duration.time, note.string, fret, note.type, tabtex._tags(beat, note),
                    )


def measure_layout(song):
    origin = song.measureHeaders[0].start
    return [
        (header.start - origin, header.length, header.timeSignature.numerator,
         header.timeSignature.denominator.value, tabtex._clean(header.marker.title) if header.marker else "")
        for header in song.measureHeaders
    ]


def selected_tempo(song, window):
    tempo = song.tempo
    changes = {}
    for track in song.tracks:
        for index, measure in enumerate(track.measures[:window.stop]):
            for voice in measure.voices:
                for beat in voice.beats:
                    change = beat.effect.mixTableChange
                    if change is None or change.tempo is None:
                        continue
                    offset = beat.start - measure.header.start
                    changes.setdefault((index, offset), set()).add(change.tempo.value)
    incoming = max((position for position in changes if position[0] < window.start), default=None)
    if incoming is not None:
        values = changes[incoming]
        if len(values) != 1:
            values = changes.get((window.start, 0), set())
        if len(values) != 1:
            raise ValueError(f"conflicting incoming tempo changes in source bar {incoming[0] + 1}")
        tempo, = values

    tempo_at_bar = {}
    current = tempo
    for (index, offset), values in sorted(changes.items()):
        if index < window.start:
            continue
        if len(values) != 1:
            raise ValueError(f"conflicting tempo changes in source bar {index + 1}")
        value, = values
        if current == value:
            continue
        if offset:
            raise ValueError(f"mid-bar tempo change in source bar {index + 1}")
        tempo_at_bar[index] = current = value
    return tempo, tempo_at_bar


def encode_part(song, window, tracks, prefixes, tempo):
    excerpt = copy(song)
    excerpt.tempo = tempo
    excerpt.measureHeaders = song.measureHeaders[window]
    excerpt.tracks = [copy(track) for track in tracks]
    for track in excerpt.tracks:
        track.measures = track.measures[window]

    encoded = tabtex.encode(excerpt, prefixes=prefixes)
    buffer = BytesIO()
    gp.write(tabtex.decode(encoded), buffer, version=(5, 1, 0))
    binary = buffer.getvalue()
    reopened = gp.parse(BytesIO(binary))
    if reopened.tempo != tempo or measure_layout(reopened) != measure_layout(excerpt):
        raise ValueError("round trip changed the measure layout or starting tempo")
    if tabtex.encode(reopened) != encoded or len(reopened.tracks) != len(tracks):
        raise ValueError("round trip changed the score text or number of tracks")
    for before, after in zip(excerpt.tracks, reopened.tracks):
        if (
            before.channel.instrument != after.channel.instrument
            or before.offset != after.offset
            or [string.value for string in before.strings] != [string.value for string in after.strings]
            or list(note_events(before)) != list(note_events(after))
        ):
            raise ValueError(f"round trip changed the instrument or note events of {before.name.strip()}")
    return encoded.encode(), binary


def extract_pair(song, first_bar, last_bar, lead_ids, backing_ids, out):
    if not 1 <= first_bar <= last_bar <= len(song.measureHeaders):
        raise ValueError("bar range is outside the score")
    track_ids = [*lead_ids, *backing_ids]
    if not lead_ids or not backing_ids or len(set(track_ids)) != len(track_ids):
        raise ValueError("pick distinct lead and backing tracks, with at least one of each")
    if any(not 1 <= track_id <= len(song.tracks) for track_id in track_ids):
        raise ValueError("track number is outside the score")

    window = slice(first_bar - 1, last_bar)
    tracks = [song.tracks[track_id - 1] for track_id in track_ids]
    boundary = len(lead_ids)
    activity = [any(heard_notes(track, window)) for track in tracks]
    if not any(activity[:boundary]) or not any(activity[boundary:]):
        raise ValueError("lead and backing must each contain notes within the excerpt")
    for track in tracks:
        notes = list(heard_notes(track, window))
        if track.isPercussionTrack:
            raise ValueError(f"{track.name.strip()} must be a pitched track")
        opening_by_string = {}
        for note in notes:
            opening_by_string.setdefault(note.string, note.type)
        if gp.NoteType.tie in opening_by_string.values():
            raise ValueError(f"{track.name.strip()} has a tie into the excerpt")

    tempo, tempo_at_bar = selected_tempo(song, window)
    prefixes = tabtex._measure_prefixes(song)[window]
    meter = song.measureHeaders[window.start].timeSignature
    directive_order = {name: index for index, name in enumerate(tabtex.MEASURE_ARGS)}
    for index, prefix in enumerate(prefixes, window.start):
        prefix[:] = [token for token in prefix if not token.startswith("\\tempo ")]
        if index == window.start and not any(token.startswith("\\ts ") for token in prefix):
            prefix.append(f"\\ts {meter.numerator} {meter.denominator.value}")
        if index in tempo_at_bar:
            prefix.append(f"\\tempo {tempo_at_bar[index]}")
        prefix.sort(key=lambda token: directive_order[token[1:].split()[0]])

    outputs = {}
    for name, selected in (("backing-input", tracks[boundary:]), ("lead-target", tracks[:boundary])):
        text, score = encode_part(song, window, selected, prefixes, tempo)
        outputs[out / f"{name}.tex"] = text
        outputs[out / f"{name}.gp5"] = score

    for path, data in outputs.items():
        if path.exists() and path.read_bytes() != data:
            raise FileExistsError(f"refusing to overwrite different contents in {path}")
    out.mkdir(parents=True, exist_ok=True)
    for path, data in outputs.items():
        path.write_bytes(data)


def instrument_role(track):
    if track.isPercussionTrack:
        return "percussion"
    program = track.channel.instrument
    if 4 <= len(track.strings) <= 6 and (32 <= program <= 39 or re.search(r"\bbass\b", track.name, re.I)):
        return "bass"
    if len(track.strings) >= 6 and (24 <= program <= 31 or re.search(r"\b(?:guitar|gtr)\b", track.name, re.I)):
        return "guitar"
    return "other"


def solo_spans(song):
    markers = [
        (header.number, header.marker.title.strip())
        for header in song.measureHeaders
        if header.marker and header.marker.title.strip()
    ]
    for index, (first, title) in enumerate(markers):
        if SOLO_MARKER.match(title) or PERFORMER_MARKER.match(title):
            last = markers[index + 1][0] - 1 if index + 1 < len(markers) else len(song.measureHeaders)
            yield first, last, title


def inspect_span(song, first, last, title, artist_pattern):
    inventory = []
    for track in song.tracks:
        role = instrument_role(track)
        if role not in {"guitar", "bass"}:
            continue
        notes = list(heard_notes(track, slice(first - 1, last)))
        if notes:
            inventory.append({
                "track": track.number, "name": track.name.strip(), "role": role,
                "notes": len(notes), "bends": sum(bool(note.effect.bend) for note in notes),
            })
    guitars = [track for track in inventory if track["role"] == "guitar"]
    all_basses = [track for track in inventory if track["role"] == "bass"]
    if len(guitars) < 2 or not all_basses:
        return inventory, [], [], "missing active backing guitar or bass"

    leads = [
        track["track"] for track in guitars
        if artist_pattern.search(track["name"]) and LEAD_NAME.search(track["name"])
    ]
    rhythms = [
        track["track"] for track in guitars
        if RHYTHM_NAME.search(track["name"]) and not LEAD_NAME.search(track["name"])
    ]
    basses = [
        track["track"] for track in all_basses
        if not re.search(r"\bextra\b", track["name"], re.I)
    ]
    if len(leads) != 1:
        return inventory, leads, rhythms + basses, "target lead is not explicitly and uniquely labeled"
    if not rhythms or len(basses) != 1:
        return inventory, leads, rhythms + basses, "rhythm guitar or primary bass assignment is ambiguous"
    performer = PERFORMER_MARKER.match(title)
    if performer and not artist_pattern.search(performer[1]):
        return inventory, leads, rhythms + basses, "section marker names another performer"
    return inventory, leads, rhythms + basses, None


def run_batch(source, out, artist_pattern, assignments):
    rows, parse_failures = [], []
    missing_sources = [name for name in assignments if not (source / name).is_file()]
    if missing_sources:
        raise ValueError(f"reviewed source files not found: {', '.join(missing_sources)}")
    for path in sorted(source.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in tabtex.GP_SUFFIXES:
            continue
        relative = path.relative_to(source)
        reviewed = assignments.get(relative.as_posix())
        if reviewed and "skip" in reviewed:
            rows.append({"source": str(path), "status": "skipped", "reason": reviewed["skip"]})
            continue
        try:
            song = gp.parse(str(path))
        except gp.GPException as error:
            parse_failures.append({"source": str(path), "reason": str(error)})
            continue
        spans = list(solo_spans(song)) if reviewed is None else [
            (part["first_bar"], part["last_bar"], part["section"]) for part in reviewed["spans"]
        ]
        for index, (first, last, title) in enumerate(spans):
            inventory, leads, backing, reason = inspect_span(song, first, last, title, artist_pattern)
            row = {
                "source": str(path), "artist": song.artist, "title": song.title,
                "first_bar": first, "last_bar": last, "section": title,
                "tracks": inventory, "lead_candidates": leads, "backing_candidates": backing,
            }
            rows.append(row)
            if reviewed is not None:
                part = reviewed["spans"][index]
                leads, backing, reason = part["lead"], part["backing"], None
                row.update(
                    assignment="reviewed", lead_tracks=leads, backing_tracks=backing,
                )
            if not reason:
                stem = relative.with_suffix("")
                example = stem.parent / f"{stem.name}-{first}-{last}"
                try:
                    extract_pair(song, first, last, leads, backing, out / example)
                except (ValueError, gp.GPException) as error:
                    reason = str(error)
                else:
                    row.update(status="ready", example=str(example))
            if reason:
                row.update(status="review", reason=reason)

    out.mkdir(parents=True, exist_ok=True)
    (out / "manifest.json").write_text(
        json.dumps({"spans": rows, "parse_failures": parse_failures}, indent=2) + "\n",
    )
    ready = sum(row["status"] == "ready" for row in rows)
    review = sum(row["status"] == "review" for row in rows)
    skipped = sum(row["status"] == "skipped" for row in rows)
    print(f"{ready}/{ready + review} spans exported")
    print(f"{review} spans need review, {skipped} sources skipped, {len(parse_failures)} files failed parsing")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    one = commands.add_parser("extract", help="extract one explicitly mapped passage")
    one.add_argument("source", type=Path)
    one.add_argument("out", type=Path)
    one.add_argument("--first-bar", type=int, required=True)
    one.add_argument("--last-bar", type=int, required=True)
    one.add_argument("--lead", type=int, nargs="+", required=True)
    one.add_argument("--backing", type=int, nargs="+", required=True)
    batch = commands.add_parser("batch", help="discover marked passages and export clear assignments")
    batch.add_argument("source", type=Path)
    batch.add_argument("out", type=Path)
    batch.add_argument("--lead-name", default=r"\bsyn(?:yster)?\b", help="lead performer name regex")
    batch.add_argument("--assignments", type=Path, help="JSON with reviewed spans keyed by source filename")
    args = parser.parse_args()
    try:
        if args.command == "batch":
            if not args.source.is_dir():
                raise ValueError(f"source folder does not exist: {args.source}")
            assignments = json.loads(args.assignments.read_text()) if args.assignments else {}
            run_batch(args.source, args.out, re.compile(args.lead_name, re.IGNORECASE), assignments)
        else:
            extract_pair(
                gp.parse(str(args.source)), args.first_bar, args.last_bar, args.lead, args.backing, args.out,
            )
    except (ValueError, OSError, re.error, gp.GPException) as error:
        print(error, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
