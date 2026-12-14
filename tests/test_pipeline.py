"""End-to-end unit and round-trip tests for FretFormer."""

from fractions import Fraction
from pathlib import Path
import sys

import guitarpro as gp
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "fretformer"))

import extract_solos
import guitar_tok
import model
import tabtex


DEMOS_DIR = ROOT / "docs" / "demos"
DEMO_NAMES = ["original-dm-gallop", "original-fmaj-ballad", "original-em-rock"]


def test_tabtex_roundtrip_on_all_demos():
    for name in DEMO_NAMES:
        gp5_path = DEMOS_DIR / f"{name}.gp5"
        first, second = tabtex.roundtrip(gp5_path)
        assert first == second, f"tabtex roundtrip drifted on {name}"


def test_demo_bar_durations_and_backing_alignment():
    for name in DEMO_NAMES:
        song = gp.parse(str(DEMOS_DIR / f"{name}.gp5"))
        backing = tabtex.decode((DEMOS_DIR / f"{name}-backing.tex").read_text())
        assert song.tempo == backing.tempo
        assert extract_solos.measure_layout(song) == extract_solos.measure_layout(backing)
        assert len(song.tracks) == 1 + len(backing.tracks)
        for tr in song.tracks:
            for h, m in zip(song.measureHeaders, tr.measures):
                dur = sum((b.duration.time for b in m.voices[0].beats), Fraction(0))
                assert dur == h.length


def test_tokenizer_roundtrip_and_controls():
    vocab = guitar_tok.LeadVocab()
    assert len(vocab) == 117
    for name in DEMO_NAMES:
        song = gp.parse(str(DEMOS_DIR / f"{name}.gp5"))
        backing = tabtex.decode((DEMOS_DIR / f"{name}-backing.tex").read_text())
        bars = guitar_tok.encode_lead_bars(song.tracks[0], vocab)
        controls = guitar_tok.classify_window_controls(bars, vocab, style="<STYLE:A7X>")
        assert len(controls) == 3
        tex, diag = guitar_tok.build_lead_tex(backing, bars, vocab, tuning=[s.value for s in song.tracks[0].strings])
        assert diag["syntax_issues"] == 0
        ev = guitar_tok.evaluate_generated_lead(tex, backing, 0)
        assert ev["playable_notation"] is True
        assert ev["exact_duration_bars"] == ev["expected_bars"]


def test_chromatic_transposition_consistency():
    backing = tabtex.decode((DEMOS_DIR / "original-em-rock-backing.tex").read_text())
    bf_orig = guitar_tok.extract_backing_features(backing, chroma_shift=0)
    bf_plus3 = guitar_tok.transpose_bar_feats(bf_orig, +3)
    bf_shifted_direct = guitar_tok.extract_backing_features(backing, chroma_shift=+3)
    assert torch.allclose(bf_plus3, bf_shifted_direct, atol=1e-5)


def test_model_forward_lora_merge_and_grammar_decoding():
    vocab = guitar_tok.LeadVocab()
    cfg = model.ModelConfig(vocab_size=len(vocab), d_model=64, nhead=4, enc_layers=1, dec_layers=2, dim_ff=128)
    net = model.GuitarSoloTransformer(cfg)

    # Forward + backward
    bf = torch.randn(2, 4, guitar_tok.BAR_FEAT_DIM)
    bpad = torch.zeros(2, 4, dtype=torch.bool)
    toks = torch.randint(0, len(vocab), (2, 32))
    bids = torch.randint(0, 4, (2, 32))
    sids = torch.randint(0, 4, (2, 32))
    prog = torch.rand(2, 32, 3)
    logits = net(bf, bpad, toks, bids, sids, prog)
    assert logits.shape == (2, 32, len(vocab))
    logits.sum().backward()

    # Exact LoRA injection and merge
    n_trainable = model.inject_lora(net, rank=4, alpha=8.0)
    assert n_trainable > 0
    net.eval()
    with torch.no_grad():
        y1 = net(bf[:1], None, toks[:1], bids[:1], sids[:1], prog[:1])
    merged_sd = model.merge_lora_state_dict(net)
    net2 = model.GuitarSoloTransformer(cfg)
    net2.load_state_dict(merged_sd, strict=True)
    net2.eval()
    with torch.no_grad():
        y2 = net2(bf[:1], None, toks[:1], bids[:1], sids[:1], prog[:1])
    assert float((y1 - y2).abs().max().item()) < 1e-5

    # Grammar-guided decoding guarantees valid exact-duration playable output even from random weights
    backing = tabtex.decode((DEMOS_DIR / "original-dm-gallop-backing.tex").read_text())
    bf_demo = guitar_tok.extract_backing_features(backing)[:4]
    lengths = [Fraction(h.length) for h in backing.measureHeaders[:4]]
    prefix = [vocab.role_ids["<ROLE:SOLO>"], vocab.dens_ids["<DENS:MED>"], vocab.style_ids["<STYLE:A7X>"]]
    gen_bars = model.generate_lead_bars(net2, bf_demo, lengths, vocab, prefix_tokens=prefix, grammar_guided=True, seed=7)
    assert len(gen_bars) == 4
    for bi, b in enumerate(gen_bars):
        ticks = sum((vocab.dur_ticks_by_id[t] for t in b if t in vocab.dur_ticks_by_id), Fraction(0))
        assert ticks == lengths[bi], f"bar {bi} ticks {ticks} != {lengths[bi]}"
