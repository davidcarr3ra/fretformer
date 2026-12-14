#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = ["PyGuitarPro>=0.9", "torch>=2.0"]
# ///
"""Evaluate a trained GuitarSoloTransformer checkpoint on fixed held-out A7X songs.

Generates raw unconstrained + grammar-guided leads, runs conditioning ablations
(real / shuffled / +3 transposed / zeroed backing), and exports verified combined
listening GP5 files (generated lead + original backing tracks).

Example:
    uv run fretformer/eval_holdout.py \
      runs/v2/stage3/best.pt \
      data/curated-solos \
      outputs/eval-v2-stage3
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
import json
from pathlib import Path
import random
import sys

import guitarpro as gp
import torch
import torch.nn.functional as F

if __package__:
    from . import build_corpus, guitar_tok, model, tabtex
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import build_corpus
    import guitar_tok
    import model
    import tabtex


@torch.no_grad()
def eval_pair_nll(
    net: model.GuitarSoloTransformer,
    bar_feats: torch.Tensor,
    lead_bars: list[list[int]],
    bar_lengths: list[Fraction],
    vocab: guitar_tok.LeadVocab,
    window_bars: int = 12,
) -> tuple[float, float]:
    net.eval()
    tot_loss = fret_loss = 0.0
    tot_toks = fret_toks = 0
    fmin, fmax = vocab.fret_min_id, vocab.fret_max_id
    n = len(lead_bars)

    for s in range(0, n, window_bars):
        e = min(n, s + window_bars)
        bf = bar_feats[s:e].unsqueeze(0).float()
        toks, bids, sids, progs = guitar_tok.build_token_alignment(lead_bars[s:e], bar_lengths[s:e], vocab)
        if len(toks) > net.cfg.max_len + 1:
            toks, bids, sids, progs = toks[:net.cfg.max_len + 1], bids[:net.cfg.max_len + 1], sids[:net.cfg.max_len + 1], progs[:net.cfg.max_len + 1]
        inp = torch.tensor([toks[:-1]], dtype=torch.long)
        tgt = torch.tensor(toks[1:], dtype=torch.long)
        bid = torch.tensor([bids[:-1]], dtype=torch.long)
        sid = torch.tensor([sids[:-1]], dtype=torch.long)
        prog = torch.tensor([progs[:-1]], dtype=torch.float32)

        logits = net(bf, None, inp, bid, sid, prog)[0]
        per_tok = F.cross_entropy(logits, tgt, ignore_index=vocab.pad_id, reduction="none")
        valid = tgt != vocab.pad_id
        tot_loss += float(per_tok[valid].sum().item())
        tot_toks += int(valid.sum().item())
        is_fret = (tgt >= fmin) & (tgt <= fmax)
        if bool(is_fret.any()):
            fret_loss += float(per_tok[is_fret].sum().item())
            fret_toks += int(is_fret.sum().item())

    return tot_loss / max(1, tot_toks), fret_loss / max(1, fret_toks)


def bar_diffs(a: list[list[int]], b: list[list[int]]) -> int:
    return sum(x != y for x, y in zip(a, b))


def _eval_one_song(job: tuple[dict, str, str, str, float, float, int]) -> dict:
    row, ckpt_path_s, a7x_dir_s, out_dir_s, temperature, top_p, seed = job
    torch.set_num_threads(4)
    vocab = guitar_tok.LeadVocab()
    ckpt = torch.load(ckpt_path_s, map_location="cpu", weights_only=False)
    cfg = model.ModelConfig.from_dict(ckpt["cfg"])
    net = model.GuitarSoloTransformer(cfg)
    net.load_state_dict(ckpt["model"])
    net.eval()

    a7x_marked = Path(a7x_dir_s)
    out_dir = Path(out_dir_s)
    song_key = guitar_tok.normalize_song_key(row.get("title", ""), row["source"])
    ex_dir = a7x_marked / row["example"]
    backing_tex = ex_dir / "backing-input.tex"
    backing_gp5 = ex_dir / "backing-input.gp5"
    lead_tex = ex_dir / "lead-target.tex"

    backing_song = tabtex.decode(backing_tex.read_text())
    ref_lead = tabtex.decode(lead_tex.read_text())
    ref_bars = guitar_tok.encode_lead_bars(ref_lead.tracks[0], vocab, max_chord_notes=3)
    bar_lengths = [Fraction(h.length) for h in backing_song.measureHeaders]

    lead_tuning = guitar_tok.infer_lead_tuning(backing_song)
    chroma_shift = 64 - lead_tuning[0]
    bar_feats = guitar_tok.extract_backing_features(backing_song, chroma_shift=chroma_shift)

    # Raw unconstrained (no anti-loop or bar-0 rest guard -> honest raw diagnostic)
    raw_bars = model.generate_lead_bars(
        net, bar_feats, bar_lengths, vocab,
        grammar_guided=False, temperature=temperature, top_p=top_p, seed=seed,
        no_bar0_rest=False, anti_loop_penalty=0.0,
    )
    raw_tex, raw_diag = guitar_tok.build_lead_tex(
        backing_song, raw_bars, vocab, track_name="Generated Lead (Raw)", tuning=lead_tuning
    )
    raw_eval = guitar_tok.evaluate_generated_lead(raw_tex, backing_song, raw_diag["syntax_issues"], ref_lead)

    # Grammar-guided solo mode (exported for listening)
    guided_bars = model.generate_lead_bars(
        net, bar_feats, bar_lengths, vocab,
        grammar_guided=True, temperature=temperature, top_p=top_p, seed=seed,
    )
    guided_tex, guided_diag = guitar_tok.build_lead_tex(
        backing_song, guided_bars, vocab, track_name="Generated Lead", tuning=lead_tuning
    )
    guided_eval = guitar_tok.evaluate_generated_lead(guided_tex, backing_song, guided_diag["syntax_issues"], ref_lead)

    # Conditioning ablations
    rng = random.Random(seed + 99)
    perm = list(range(len(bar_lengths)))
    rng.shuffle(perm)
    if perm == list(range(len(bar_lengths))):
        perm = perm[1:] + perm[:1]
    shuf_bf = bar_feats[perm]
    tr3_bf = guitar_tok.transpose_bar_feats(bar_feats, +3)
    zero_bf = guitar_tok.zero_harmonic_backing(bar_feats)

    shuf_bars = model.generate_lead_bars(
        net, shuf_bf, bar_lengths, vocab,
        grammar_guided=True, temperature=temperature, top_p=top_p, seed=seed,
    )
    shuf_tex, shuf_diag = guitar_tok.build_lead_tex(backing_song, shuf_bars, vocab, tuning=lead_tuning)
    shuf_eval = guitar_tok.evaluate_generated_lead(shuf_tex, backing_song, shuf_diag["syntax_issues"])

    tr3_bars = model.generate_lead_bars(
        net, tr3_bf, bar_lengths, vocab,
        grammar_guided=True, temperature=temperature, top_p=top_p, seed=seed,
    )
    tr3_tex, tr3_diag = guitar_tok.build_lead_tex(backing_song, tr3_bars, vocab, tuning=lead_tuning)
    tr3_vs_orig = guitar_tok.evaluate_generated_lead(tr3_tex, backing_song, tr3_diag["syntax_issues"])
    tr3_vs_plus3 = guitar_tok.evaluate_generated_lead(
        tr3_tex, guitar_tok.transpose_song_copy(backing_song, +3), tr3_diag["syntax_issues"]
    )

    zero_bars = model.generate_lead_bars(
        net, zero_bf, bar_lengths, vocab,
        grammar_guided=True, temperature=temperature, top_p=top_p, seed=seed,
    )
    zero_tex, zero_diag = guitar_tok.build_lead_tex(backing_song, zero_bars, vocab, tuning=lead_tuning)
    zero_eval = guitar_tok.evaluate_generated_lead(zero_tex, backing_song, zero_diag["syntax_issues"])

    nll_real, fnll_real = eval_pair_nll(net, bar_feats, ref_bars, bar_lengths, vocab)
    nll_shuf, fnll_shuf = eval_pair_nll(net, shuf_bf, ref_bars, bar_lengths, vocab)
    nll_tr3, fnll_tr3 = eval_pair_nll(net, tr3_bf, ref_bars, bar_lengths, vocab)
    nll_zero, fnll_zero = eval_pair_nll(net, zero_bf, ref_bars, bar_lengths, vocab)

    prefix = row["example"]
    (out_dir / f"{prefix}-lead-raw.tex").write_text(raw_tex)
    (out_dir / f"{prefix}-lead-generated.tex").write_text(guided_tex)
    gp.write(tabtex.decode(guided_tex), str(out_dir / f"{prefix}-lead-generated.gp5"), version=(5, 1, 0))
    combined = guitar_tok.export_combined_listening_gp5(
        backing_gp5, guided_tex, out_dir / f"{prefix}-generated-with-backing.gp5"
    )
    ref_eval = guitar_tok.evaluate_generated_lead(lead_tex.read_text(), backing_song, 0)

    return {
        "example": prefix,
        "song_key": song_key,
        "bars": [row["first_bar"], row["last_bar"]],
        "reference": {
            "notes": ref_eval["total_notes"],
            "bends": ref_eval["bends"],
            "fret_range": [ref_eval["fret_min"], ref_eval["fret_max"]],
            "in_bar_pc": ref_eval["in_bar_backing_pc_rate"],
            "in_song_pc": ref_eval["in_song_backing_pc_rate"],
            "top_pcs": ref_eval["top_pitch_classes"],
        },
        "raw_unconstrained": raw_eval,
        "grammar_guided": guided_eval,
        "conditioning": {
            "nll_real": round(nll_real, 4),
            "nll_shuf": round(nll_shuf, 4),
            "nll_tr3": round(nll_tr3, 4),
            "nll_zero": round(nll_zero, 4),
            "fret_nll_real": round(fnll_real, 4),
            "fret_nll_shuf": round(fnll_shuf, 4),
            "fret_nll_tr3": round(fnll_tr3, 4),
            "fret_nll_zero": round(fnll_zero, 4),
            "bars_changed_shuf": bar_diffs(guided_bars, shuf_bars),
            "bars_changed_tr3": bar_diffs(guided_bars, tr3_bars),
            "bars_changed_zero": bar_diffs(guided_bars, zero_bars),
            "shuf_in_bar_pc": shuf_eval["in_bar_backing_pc_rate"],
            "tr3_vs_orig_bar_pc": tr3_vs_orig["in_bar_backing_pc_rate"],
            "tr3_vs_plus3_bar_pc": tr3_vs_plus3["in_bar_backing_pc_rate"],
            "tr3_vs_orig_song_pc": tr3_vs_orig["in_song_backing_pc_rate"],
            "tr3_vs_plus3_song_pc": tr3_vs_plus3["in_song_backing_pc_rate"],
            "zero_in_bar_pc": zero_eval["in_bar_backing_pc_rate"],
        },
        "combined_export": combined,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("a7x_marked", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--holdout", nargs="+", default=build_corpus.FIXED_A7X_HOLDOUT)
    ap.add_argument("--temperature", type=float, default=0.88)
    ap.add_argument("--top-p", type=float, default=0.92)
    ap.add_argument("--seed", type=int, default=123)
    args = ap.parse_args()

    manifest = json.loads((args.a7x_marked / "manifest.json").read_text())
    args.out.mkdir(parents=True, exist_ok=True)
    jobs = []
    for row in manifest["spans"]:
        if row.get("status") != "ready":
            continue
        song_key = guitar_tok.normalize_song_key(row.get("title", ""), row["source"])
        if guitar_tok.matches_holdout(song_key, row["source"], args.holdout):
            jobs.append((row, str(args.checkpoint), str(args.a7x_marked), str(args.out), args.temperature, args.top_p, args.seed))

    with ProcessPoolExecutor(max_workers=min(4, max(1, len(jobs)))) as pool:
        results = list(pool.map(_eval_one_song, jobs))

    for ex_rep in results:
        raw_eval = ex_rep["raw_unconstrained"]
        g = ex_rep["grammar_guided"]
        c = ex_rep["conditioning"]
        print(
            f"  {ex_rep['example']:38s}  raw_exact={raw_eval['exact_duration_bars']}/{raw_eval['expected_bars']}  "
            f"notes={g['total_notes']:3d} bends={g['bends']:2d} frets={g['fret_min']}-{g['fret_max']}  "
            f"bar_pc={g['in_bar_backing_pc_rate']:.2f} (shuf={c['shuf_in_bar_pc']:.2f}, +3v+3={c['tr3_vs_plus3_bar_pc']:.2f}, zero={c['zero_in_bar_pc']:.2f})  "
            f"nll={c['nll_real']:.3f} fret_nll={c['fret_nll_real']:.3f}(shuf={c['fret_nll_shuf']:.3f}, +3={c['fret_nll_tr3']:.3f})",
            flush=True,
        )

    summary = {"checkpoint": str(args.checkpoint), "results": results}
    (args.out / "eval-report.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Wrote {args.out / 'eval-report.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
