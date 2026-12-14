# FretFormer

**FretFormer** is a 29.3M-parameter, bar-conditioned, notation-only Transformer that writes playable electric guitar solos directly in Guitar Pro tablature (`.gp5`) over arbitrary supplied rhythm guitar and bass backing tracks, then specializes onto a target guitarist's style via 3-stage training and LoRA.

Instead of generating audio and relying on lossy audio-to-tab transcription, FretFormer models guitar tablature natively—predicting exact strings, frets, rhythms, tuplets, bends, vibrato, slides, hammer-ons/pull-offs, and sweep arpeggios aligned bar-for-bar to the backing score.

> **Live Interactive Browser Demos:** [**Play all 3 generated solos with scrolling guitar tablature & track mixer →**](https://davidcarr3ra.github.io/fretformer/) (powered by alphaTab; no Guitar Pro install needed).

---

## Highlights

- **Lossless Guitar Pro ↔ Text Codec (`tabtex.py`):** Bidirectional Guitar Pro 3/4/5 ↔ alphaTex-superset converter verified with exact note-event, tuning, tempo, and measure-layout round-trip checks.
- **Compact 117-Token Guitar Vocabulary (`guitar_tok.py`):** Factored duration (`Fraction`-exact ticks including 3/5/6/7-tuplets), string (`1–6`), fret (`0–24`, `TIE`, `DEAD`), articulation/bend shapes, and explicit `<ROLE:*> / <DENS:*> / <STYLE:*>` control tokens.
- **Tuning-Aware 4-Beat Backing Conditioning:** Converts multi-track backing scores (any mix of rhythm guitars, acoustic guitars, bass, or keys across Drop D, Drop C#, E standard, capos) into a unified 140-dim per-bar harmonic/rhythmic representation with exact **chromatic transposition augmentation**.
- **29.3M RoPE + SwiGLU Architecture (`model.py`):** 3-layer bidirectional backing encoder + 10-layer causal lead decoder with 1-bar harmonic lookahead, beat-slot chroma injection, exact bar-progress embeddings, PyTorch SDPA (FlashAttention in BF16), native weight-merging LoRA, and optional grammar-guided decoding + best-of-N musicality reranking.
- **Three-Stage Training on Modal L40S (`modal_train.py`):** Broad pretraining (~350M–440M tokens) → auto-mined non-looping solo-over-backing training (~2,200 solos) → low-rank artist style adaptation—total cloud cost ~\$4 per full run.

---

## Architecture

```text
Backing Score (.gp5 / tabtex — any # of rhythm guitars, bass, keys, tunings)
  │
  ▼  Tuning-aware 4-beat-grid feature extractor (140 dims / bar)
  │  [4×(12-dim chord chroma + 12-dim bass chroma + density/register/active),
  │   bar chroma + bass, prev/next harmonic delta, tempo, meter, solo position]
  │
  ▼  Bidirectional Backing Encoder (3 layers, d=384, 6 heads, RoPE, RMSNorm, SwiGLU)
  │  → contextualized bar memory across the full solo arc
  │
  ▼  Per-token conditioning + cross-attention
┌──────────────────────────────────────────────────────────────────────┐
│  Causal Lead Decoder (10 layers, d=384, 6 heads, RoPE, SwiGLU, SDPA) │
│                                                                      │
│  Prefix: <BOS> <ROLE:SOLO> <DENS:MED|FAST> <STYLE:TARGET>            │
│  Token input at step t:                                              │
│      tok_emb(x_t)                                                    │
│    + cur_bar_mem[bar(t)]          (current bar + global solo arc)    │
│    + next_bar_proj[bar(t) + 1]    (1-bar harmonic lookahead)         │
│    + slot_proj[bar(t), beat_slot] (sub-bar chord changes)            │
│    + prog_proj[elapsed, rem, end] (exact bar tick budget)            │
└──────────────────────────────────────────────────────────────────────┘
  │
  ▼  117-token structured lead stream → tabtex.decode() → merged .gp5
```

---

## Three-Stage Training & Iterative Diagnostics (`v0 → v1 → v2`)

All evaluations enforce **strict song-level holdouts** (4 diverse target-artist songs completely excluded from Stages 1, 2, and 3, audited across all training shards for zero alternate-version, cover, or medley leakage).

### Conditioning Ablation (v0 Scratch Baseline, 2.9M params, 19 pairs)
Even on a tiny 19-pair local holdout (*Seize the Day*, bars 51–62), chromatic transposition augmentation forced genuine harmonic grounding on an unseen song:

| Backing Condition (Unseen Song) | Bars Changed | In-Bar PC Overlap | In-Key PC Overlap | Fret-Only NLL (↓) |
|---|---:|---:|---:|---:|
| **Real backing** | — | **70.0%** | **89.5%** | **2.179** |
| Shuffled backing bars | 12 / 12 | 52.1% | 73.6% | 2.165 |
| Transposed `+3` backing (vs. orig key) | 12 / 12 | 33.3% | 40.1% | 2.376 |
| Transposed `+3` backing (vs. `+3` key) | 12 / 12 | **61.7%** | **85.9%** | — |
| Zeroed backing | 12 / 12 | 31.6% | 63.2% | 2.517 |

### Scaling & Diagnosis (`v0 → v1 → v2`)

| Iteration | Training Setup | Unconstrained Exact Bars | Key Findings |
|---|---|---:|---|
| **v0** (2.9M) | 19 pairs from scratch (323 bars) | 8 / 12 (66.7%) | Proved unseen-song key conditioning (`+3` shift test), but drifted on bar durations and stayed in a narrow fret box. |
| **v1** (29.3M) | Stage 1 (16.5k songs, 440M tok) → Stage 2 (1,108 marked solos) → Stage 3 LoRA (16 pairs) | **55 / 55 (100%)** | Holdout NLL dropped `2.56 → 1.04` and fret NLL beat shuffled backing on all 4 unseen songs—**but** inspecting raw `.tex` revealed Stage 1's rhythm-chug and bar-0 rest priors (`P(DUR:1 REST) = 57%` at bar 0) causing repetitive looping. |
| **v2** (29.3M) | Added `<ROLE:*>/<DENS:*>/<STYLE:*>` control tokens in Stage 1, unmarked non-looping solo mining (**2,201 solos**, 512 artists) in Stage 2, expanded Stage 3 (**39 solos**, 31 songs + metal contrast replay), and Best-of-16 backing-only musicality reranking | **55 / 55 (100%)** | Eliminated rhythm/rest collapse; unlocked 3-string sweep arpeggios, harmonic-minor leading-tone resolutions, 5-string descending runs, and **82–100% in-key** solos across all 4 unseen songs. |

### v2 Results on the 4 Permanently Held-Out Songs

| Held-Out Song | Tempo | Raw Exact Bars | Unique Bars | Unique Durs | Techniques (Bend / Vib / Slide / H-P) | Fret Span (Strings) | In-Bar / In-Key PC |
|---|---:|---:|---:|---:|---|---|---:|
| Holdout A (*Bat Country*, 16 bars) | 125 BPM | **16 / 16** | 94% | 9 | 2 / 8 / 2 / 0 | `3–22` (1–3) | 56% / **82%** |
| Holdout B (*Second Heartbeat*, 17 bars) | 90 BPM | **17 / 17** | 100% | 11 | 19 / 8 / 2 / 8 | `8–16` (1–5) | 66% / **92%** |
| Holdout C (*Gunslinger*, 10 bars) | 83 BPM | **10 / 10** | 100% | 8 | 6 / 2 / 1 / 11 | `3–13` (2–4) | 86% / **100%** |
| Holdout D (*Seize the Day*, 12 bars) | 70 BPM | **12 / 12** | 100% | 7 | 0 / 0 / 0 / 27 | `8–17` (1–3) | 87% / **99%** |

---

## Original Royalty-Free Demos

To verify generalization beyond any artist's song templates (and keep the public repository free of copyrighted tabs), `docs/demos/` contains **3 original backing progressions** paired with solos generated by the trained v2 model:

| Demo | Tuning & Feel | Notes / Frets | In-Key PC | Files |
|---|---|---|---:|---|
| **D Minor Metal Gallop** | Drop D · 136 BPM · 12 bars | 104 notes · 7 bends · frets `10–20` | **98%** | [`.gp5`](docs/demos/original-dm-gallop.gp5) · [backing `.tex`](docs/demos/original-dm-gallop-backing.tex) · [lead `.tex`](docs/demos/original-dm-gallop-lead.tex) |
| **F Major Melodic Ballad** | Drop D · 76 BPM · 12 bars | 92 notes · 3 bends · 8 slides · frets `6–20` | **96%** | [`.gp5`](docs/demos/original-fmaj-ballad.gp5) · [backing `.tex`](docs/demos/original-fmaj-ballad-backing.tex) · [lead `.tex`](docs/demos/original-fmaj-ballad-lead.tex) |
| **E Minor Driving Rock** | E Standard · 118 BPM · 12 bars | 134 notes · 5 bends · frets `0–22` | **99%** | [`.gp5`](docs/demos/original-em-rock.gp5) · [backing `.tex`](docs/demos/original-em-rock-backing.tex) · [lead `.tex`](docs/demos/original-em-rock-lead.tex) |

*Notice the third demo is in **E minor (E standard)**—both an unseen key and a different tuning from Drop D—yet achieves 99% in-key accuracy across frets `0–22`.*

---

## Project Layout

```text
fretformer/
├── tabtex.py          # Guitar Pro 3/4/5 <-> alphaTex-superset lossless codec
├── extract_solos.py   # Verified aligned backing/lead pair extractor
├── guitar_tok.py      # 117-token vocabulary, control-token classifier, tuning-aware backing features
├── solo_baseline.py   # Compact 2.9M local baseline + song-level holdout & conditioning ablations
├── build_corpus.py    # Parallel dedupe, artist-split sharding, marked + unmarked solo mining
├── model.py           # 29.3M RoPE + SwiGLU Transformer, native LoRA, grammar decoder, best-of-N scorer
├── modal_train.py     # Sleep-proof 3-stage Modal L40S training + GPU best-of-16 generation
└── eval_holdout.py    # Parallel multi-song holdout evaluator + combined listening GP5 exporter
tests/
└── test_pipeline.py   # Codec round-trip, transposition invariance, LoRA merge, grammar decoding tests
docs/
├── index.html         # Interactive browser tab + audio player (alphaTab)
└── demos/             # 3 original royalty-free backing + generated solo GP5/tex demos
```

---

## Quickstart

### 1. Run tests (offline, ~3 seconds)
```bash
uv run --with PyGuitarPro --with torch --with pytest pytest
```

### 2. Encode / decode any Guitar Pro file
```bash
uv run fretformer/tabtex.py encode song.gp5 song.tex
uv run fretformer/tabtex.py decode song.tex out.gp5
uv run fretformer/tabtex.py check path/to/gp_files
```

### 3. Build shards from your own GP3/GP4/GP5 library (e.g., DadaGP or personal tabs)
*No copyrighted tabs or model weights are included in this repository.*
```bash
uv run fretformer/build_corpus.py data/raw data/curated-solos data/corpus_v2 --workers 14
```

### 4. Train all 3 stages on Modal L40S
```bash
modal volume create guitar-tabs-corpus
modal volume put guitar-tabs-corpus data/corpus_v2 /corpus_v2
modal deploy fretformer/modal_train.py
modal run fretformer/modal_train.py --stage all --run v2
```

---

## License

MIT License — see [LICENSE](LICENSE).
