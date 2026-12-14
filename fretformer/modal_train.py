#!/usr/bin/env python3
"""Modal L40S GPU training pipeline for Stages 1, 2, and 3 of the GuitarSoloTransformer.

Upload local corpus shards once:
    modal volume put guitar-tabs-corpus data/corpus_v2 /corpus_v2

Run stages:
    modal run fretformer/modal_train.py --stage stage1 --run v2 --s1-epochs 4
    modal run fretformer/modal_train.py --stage stage2 --run v2 --s2-epochs 6
    modal run fretformer/modal_train.py --stage stage3 --run v2 --s3-epochs 12

Download checkpoints locally:
    modal volume get guitar-tabs-corpus /runs/v2 runs/v2
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import random
import sys
import time

import modal

# Ensure local modules resolve both locally and inside Modal containers
_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

VOL_NAME = "guitar-tabs-corpus"
DATA_DIR = "/data"
CORPUS_DIR = f"{DATA_DIR}/corpus_v2"
RUNS_DIR = f"{DATA_DIR}/runs"
HOURS = 3600

vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch==2.6.0",
        "PyGuitarPro>=0.9",
        extra_index_url="https://download.pytorch.org/whl/cu124",
    )
    .add_local_python_source("guitar_tok", "model", "tabtex", "extract_solos")
)

app = modal.App("guitar-tabs-train")


# ---------------------------------------------------------------- dataset & collation

def _load_shards(stage_dir: Path, prefix: str) -> list[dict]:
    import torch

    paths = sorted(stage_dir.glob(f"{prefix}_*.pt"))
    items: list[dict] = []
    for p in paths:
        items.extend(torch.load(p, map_location="cpu", weights_only=False))
    return items


def _build_window_index(
    items: list[dict],
    window_bars: int,
    stride: int,
    nearby_repeat: int = 1,
    filter_active_solos: bool = False,
    vocab=None,
) -> list[tuple[int, int, int]]:
    import guitar_tok

    windows: list[tuple[int, int, int]] = []
    dur1_id = vocab.stoi["DUR:1"] if vocab is not None else -1
    for idx, it in enumerate(items):
        n = int(it["n_bars"])
        reps = nearby_repeat if it.get("nearby", False) else 1
        if n <= window_bars:
            spans = [(0, n)]
        else:
            starts = list(range(0, n - window_bars + 1, stride))
            if starts[-1] != n - window_bars:
                starts.append(n - window_bars)
            spans = [(s, s + window_bars) for s in starts]
        for s, e in spans:
            if filter_active_solos and vocab is not None:
                bars = guitar_tok.unpack_bars(it["tokens"], it["bar_offsets"], s, e)
                # Drop windows that start with a whole-bar rest or are mostly rests/single-note chugging
                if bars and len(bars[0]) >= 3 and bars[0][1] == dur1_id and bars[0][2] == vocab.rest_id:
                    continue
                rest_bars = sum(1 for b in bars if len(b) >= 3 and b[1] == dur1_id and b[2] == vocab.rest_id)
                if rest_bars > max(1, int(0.15 * len(bars))):
                    continue
                frets = {t for b in bars for t in b if vocab.fret_min_id <= t <= vocab.fret_max_id}
                if len(frets) < 4:
                    continue
            for _ in range(reps):
                windows.append((idx, s, e))
    return windows


def _make_dataset(
    items: list[dict],
    windows: list[tuple[int, int, int]],
    vocab,
    *,
    max_len: int = 1024,
    transpose_aug: bool = True,
    max_shift: int = 4,
    backing_drop_prob: float = 0.0,
    force_role: str | None = None,
    force_style: str | None = None,
):
    import torch
    from torch.utils.data import Dataset
    import guitar_tok

    class BarWindowDataset(Dataset):
        def __len__(self) -> int:
            return len(windows)

        def __getitem__(self, i: int) -> dict:
            item_idx, s, e = windows[i]
            it = items[item_idx]
            bars = guitar_tok.unpack_bars(it["tokens"], it["bar_offsets"], s, e)
            bf = it["bar_feats"][s:e].to(torch.float32)
            bar_ticks = it["bar_ticks"][s:e].tolist()

            # Compute style tag from metadata before transposition
            if force_style is not None:
                style_tok = force_style
            elif it.get("artist") == "avenged-sevenfold":
                style_tok = "<STYLE:A7X>"
            elif it.get("nearby", False):
                style_tok = "<STYLE:METAL>"
            else:
                style_tok = "<STYLE:OTHER>"

            prefix_tokens = guitar_tok.classify_window_controls(
                bars, vocab, style=style_tok, force_role=force_role
            )

            if transpose_aug:
                lo, hi = guitar_tok.valid_shift_bounds(bars, vocab, max_shift=max_shift)
                shift = random.randint(lo, hi) if hi > lo else lo
            else:
                shift = 0

            if shift != 0:
                bf = guitar_tok.transpose_bar_feats(bf, shift)
                bars = [[vocab.transpose_token(tid, shift) for tid in bar] for bar in bars]

            if backing_drop_prob > 0.0 and random.random() < backing_drop_prob:
                bf = guitar_tok.zero_harmonic_backing(bf)

            toks, bids, sids, progs = guitar_tok.build_token_alignment(
                bars, bar_ticks, vocab, prefix_tokens=prefix_tokens
            )
            if len(toks) > max_len + 1:
                toks = toks[:max_len + 1]
                bids = bids[:max_len + 1]
                sids = sids[:max_len + 1]
                progs = progs[:max_len + 1]

            # Mask out control prefix tokens from loss targets (model conditions on them, doesn't predict them)
            tgt = list(toks[1:])
            for k in range(min(len(prefix_tokens), len(tgt))):
                tgt[k] = vocab.pad_id

            return {
                "bar_feats": bf,
                "inp_tokens": toks[:-1],
                "tgt_tokens": tgt,
                "inp_bar_ids": bids[:-1],
                "inp_slot_ids": sids[:-1],
                "inp_prog": progs[:-1],
            }

    return BarWindowDataset()


def _collate_fn(vocab_pad_id: int):
    import torch
    import guitar_tok

    def collate(batch: list[dict]) -> dict[str, torch.Tensor]:
        bsz = len(batch)
        max_bars = max(x["bar_feats"].shape[0] for x in batch)
        max_t = max(len(x["inp_tokens"]) for x in batch)

        bf_t = torch.zeros((bsz, max_bars, guitar_tok.BAR_FEAT_DIM), dtype=torch.float32)
        bpad_t = torch.ones((bsz, max_bars), dtype=torch.bool)
        inp_t = torch.full((bsz, max_t), vocab_pad_id, dtype=torch.long)
        tgt_t = torch.full((bsz, max_t), vocab_pad_id, dtype=torch.long)
        bid_t = torch.zeros((bsz, max_t), dtype=torch.long)
        sid_t = torch.zeros((bsz, max_t), dtype=torch.long)
        prog_t = torch.zeros((bsz, max_t, 3), dtype=torch.float32)

        for i, x in enumerate(batch):
            nb = x["bar_feats"].shape[0]
            L = len(x["inp_tokens"])
            bf_t[i, :nb] = x["bar_feats"]
            bpad_t[i, :nb] = False
            inp_t[i, :L] = torch.tensor(x["inp_tokens"], dtype=torch.long)
            tgt_t[i, :L] = torch.tensor(x["tgt_tokens"], dtype=torch.long)
            bid_t[i, :L] = torch.tensor(x["inp_bar_ids"], dtype=torch.long)
            sid_t[i, :L] = torch.tensor(x["inp_slot_ids"], dtype=torch.long)
            prog_t[i, :L] = torch.tensor(x["inp_prog"], dtype=torch.float32)

        return {
            "bar_feats": bf_t,
            "bar_pad_mask": bpad_t,
            "inp_tokens": inp_t,
            "tgt_tokens": tgt_t,
            "inp_bar_ids": bid_t,
            "inp_slot_ids": sid_t,
            "inp_prog": prog_t,
        }

    return collate


def _evaluate_loader(net, loader, vocab, device) -> dict[str, float]:
    import torch
    import torch.nn.functional as F

    net.eval()
    tot_loss = 0.0
    tot_toks = 0
    fret_loss = 0.0
    fret_toks = 0
    fmin, fmax = vocab.fret_min_id, vocab.fret_max_id

    with torch.no_grad():
        for batch in loader:
            bf = batch["bar_feats"].to(device, non_blocking=True)
            bpad = batch["bar_pad_mask"].to(device, non_blocking=True)
            inp = batch["inp_tokens"].to(device, non_blocking=True)
            tgt = batch["tgt_tokens"].to(device, non_blocking=True)
            bid = batch["inp_bar_ids"].to(device, non_blocking=True)
            sid = batch["inp_slot_ids"].to(device, non_blocking=True)
            prog = batch["inp_prog"].to(device, non_blocking=True)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = net(bf, bpad, inp, bid, sid, prog)
                per_tok = F.cross_entropy(
                    logits.reshape(-1, logits.size(-1)).float(),
                    tgt.reshape(-1),
                    ignore_index=vocab.pad_id,
                    reduction="none",
                )
            flat_tgt = tgt.reshape(-1)
            valid = flat_tgt != vocab.pad_id
            tot_loss += float(per_tok[valid].sum().item())
            tot_toks += int(valid.sum().item())

            is_fret = (flat_tgt >= fmin) & (flat_tgt <= fmax)
            if bool(is_fret.any()):
                fret_loss += float(per_tok[is_fret].sum().item())
                fret_toks += int(is_fret.sum().item())

    return {
        "nll": round(tot_loss / max(1, tot_toks), 4),
        "fret_nll": round(fret_loss / max(1, fret_toks), 4),
        "tokens": tot_toks,
    }


def _run_training(
    *,
    stage_name: str,
    run: str,
    train_items: list[dict],
    val_items: list[dict],
    a7x_holdout_items: list[dict],
    init_ckpt: Path | None,
    epochs: int,
    batch_size: int,
    grad_accum: int,
    lr: float,
    weight_decay: float,
    dropout: float,
    label_smoothing: float,
    window_bars: int,
    stride: int,
    nearby_repeat: int,
    backing_drop_prob: float,
    max_len: int,
    seed: int,
    eval_every_steps: int,
    select_by_val: bool,
    overwrite: bool = False,
    lora_rank: int = 0,
    filter_active_solos: bool = False,
    force_role: str | None = None,
    a7x_eval_style: str = "<STYLE:METAL>",
) -> dict:
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader
    import guitar_tok
    import model

    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    device = torch.device("cuda")
    vocab = guitar_tok.LeadVocab()
    out_dir = Path(RUNS_DIR) / run / stage_name
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load or initialize model
    latest_path = out_dir / "latest.pt"
    start_epoch = 1
    global_step = 0
    best_val = float("inf")
    history: list[dict] = []

    if latest_path.is_file() and not overwrite:
        ckpt = torch.load(latest_path, map_location="cpu", weights_only=False)
        cfg = model.ModelConfig.from_dict(ckpt["cfg"])
        cfg.dropout = dropout
        net = model.GuitarSoloTransformer(cfg).to(device)
        net.load_state_dict(ckpt["model"])
        start_epoch = ckpt["epoch"] + 1
        global_step = ckpt["global_step"]
        best_val = ckpt.get("best_val", float("inf"))
        history = ckpt.get("history", [])
        print(f"[{stage_name}] Resuming from {latest_path} at epoch {start_epoch}", flush=True)
    elif init_ckpt is not None and init_ckpt.is_file():
        ckpt = torch.load(init_ckpt, map_location="cpu", weights_only=False)
        cfg = model.ModelConfig.from_dict(ckpt["cfg"])
        cfg.dropout = dropout
        net = model.GuitarSoloTransformer(cfg).to(device)
        net.load_state_dict(ckpt["model"])
        print(f"[{stage_name}] Initialized weights from {init_ckpt}", flush=True)
    else:
        cfg = model.ModelConfig(vocab_size=len(vocab), dropout=dropout, max_len=max_len)
        net = model.GuitarSoloTransformer(cfg).to(device)
        print(f"[{stage_name}] Initialized fresh model ({sum(p.numel() for p in net.parameters()):,} params)", flush=True)

    n_params = sum(p.numel() for p in net.parameters())
    if lora_rank > 0:
        n_trainable = model.inject_lora(net, rank=lora_rank, alpha=float(lora_rank * 2), dropout=dropout, train_head=True)
        net = net.to(device)
        print(f"[{stage_name}] Injected LoRA rank={lora_rank}: {n_trainable:,}/{n_params:,} trainable params", flush=True)
    else:
        n_trainable = n_params

    train_windows = _build_window_index(
        train_items, window_bars, stride, nearby_repeat=nearby_repeat,
        filter_active_solos=filter_active_solos, vocab=vocab,
    )
    val_windows = _build_window_index(
        val_items, window_bars, window_bars, nearby_repeat=1,
        filter_active_solos=filter_active_solos, vocab=vocab,
    ) if val_items else []
    a7x_windows = _build_window_index(a7x_holdout_items, window_bars, window_bars, nearby_repeat=1)

    train_ds = _make_dataset(
        train_items, train_windows, vocab,
        max_len=max_len, transpose_aug=True, max_shift=4,
        backing_drop_prob=backing_drop_prob, force_role=force_role,
    )
    val_ds = _make_dataset(
        val_items, val_windows, vocab, max_len=max_len, transpose_aug=False,
        backing_drop_prob=0.0, force_role=force_role,
    ) if val_windows else None
    a7x_ds = _make_dataset(
        a7x_holdout_items, a7x_windows, vocab, max_len=max_len, transpose_aug=False,
        backing_drop_prob=0.0, force_role="<ROLE:SOLO>", force_style=a7x_eval_style,
    )

    collate = _collate_fn(vocab.pad_id)
    n_workers = 4 if len(train_windows) >= 500 else 0
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, collate_fn=collate,
        num_workers=n_workers, pin_memory=True, drop_last=len(train_windows) > batch_size,
        persistent_workers=n_workers > 0,
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, collate_fn=collate,
        num_workers=2 if val_ds and len(val_windows) >= 128 else 0, pin_memory=True,
    ) if val_ds else None
    a7x_loader = DataLoader(a7x_ds, batch_size=16, shuffle=False, collate_fn=collate)

    # Decay only 2D+ weight matrices (not norms/embeddings/biases)
    decay_params = [p for n, p in net.named_parameters() if p.requires_grad and p.ndim >= 2 and "emb" not in n]
    nodecay_params = [p for n, p in net.named_parameters() if p.requires_grad and (p.ndim < 2 or "emb" in n)]
    opt = torch.optim.AdamW(
        [{"params": decay_params, "weight_decay": weight_decay}, {"params": nodecay_params, "weight_decay": 0.0}],
        lr=lr, betas=(0.9, 0.95), fused=True,
    )

    steps_per_epoch = max(1, math.ceil(len(train_loader) / grad_accum))
    total_steps = max(1, steps_per_epoch * epochs)
    warmup_steps = max(1, min(400, int(0.05 * total_steps)))

    def lr_at(step: int) -> float:
        if step < warmup_steps:
            return lr * (step + 1) / warmup_steps
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))

    print(
        f"[{stage_name}] GPU={torch.cuda.get_device_name(0)} params={n_params/1e6:.2f}M "
        f"train_items={len(train_items)} train_windows={len(train_windows)} "
        f"val_windows={len(val_windows)} a7x_holdout_windows={len(a7x_windows)} "
        f"epochs={epochs} total_steps={total_steps} bs={batch_size}x{grad_accum}",
        flush=True,
    )

    # Initial zero-shot evaluation before training begins
    init_a7x = _evaluate_loader(net, a7x_loader, vocab, device)
    init_val = _evaluate_loader(net, val_loader, vocab, device) if val_loader else None
    print(f"[{stage_name}] Init eval -> val={init_val}  a7x_holdout={init_a7x}", flush=True)

    t0 = time.time()
    tokens_seen = 0

    for epoch in range(start_epoch, epochs + 1):
        net.train()
        ep_loss = 0.0
        ep_toks = 0
        opt.zero_grad(set_to_none=True)

        for micro_idx, batch in enumerate(train_loader, 1):
            bf = batch["bar_feats"].to(device, non_blocking=True)
            bpad = batch["bar_pad_mask"].to(device, non_blocking=True)
            inp = batch["inp_tokens"].to(device, non_blocking=True)
            tgt = batch["tgt_tokens"].to(device, non_blocking=True)
            bid = batch["inp_bar_ids"].to(device, non_blocking=True)
            sid = batch["inp_slot_ids"].to(device, non_blocking=True)
            prog = batch["inp_prog"].to(device, non_blocking=True)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = net(bf, bpad, inp, bid, sid, prog)
                loss = F.cross_entropy(
                    logits.reshape(-1, logits.size(-1)),
                    tgt.reshape(-1),
                    ignore_index=vocab.pad_id,
                    label_smoothing=label_smoothing,
                )

            (loss / grad_accum).backward()
            toks = int((tgt != vocab.pad_id).sum().item())
            ep_loss += float(loss.item()) * toks
            ep_toks += toks
            tokens_seen += toks

            is_step = (micro_idx % grad_accum == 0) or (micro_idx == len(train_loader))
            if is_step:
                cur_lr = lr_at(global_step)
                for pg in opt.param_groups:
                    pg["lr"] = cur_lr
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                global_step += 1

                if eval_every_steps > 0 and global_step % eval_every_steps == 0:
                    elapsed = time.time() - t0
                    tok_s = tokens_seen / max(1e-3, elapsed)
                    val_m = _evaluate_loader(net, val_loader, vocab, device) if val_loader else None
                    a7x_m = _evaluate_loader(net, a7x_loader, vocab, device)
                    net.train()
                    row = {
                        "epoch": epoch, "step": global_step, "lr": round(cur_lr, 6),
                        "train_loss": round(ep_loss / max(1, ep_toks), 4),
                        "val": val_m, "a7x_holdout": a7x_m,
                        "tokens_seen": tokens_seen, "tok_per_s": int(tok_s), "elapsed_s": round(elapsed, 1),
                    }
                    history.append(row)
                    print(
                        f"  [{stage_name}] ep {epoch}/{epochs} step {global_step}/{total_steps} "
                        f"lr={cur_lr:.2e} train={row['train_loss']:.4f} "
                        f"val={val_m['nll'] if val_m else None} "
                        f"a7x={a7x_m['nll']:.4f}(fret={a7x_m['fret_nll']:.4f}) "
                        f"{int(tok_s/1000)}k tok/s ({elapsed:.0f}s)",
                        flush=True,
                    )
                    if select_by_val and val_m is not None and val_m["nll"] < best_val:
                        best_val = val_m["nll"]
                        torch.save({"cfg": cfg.to_dict(), "model": net.state_dict(), "vocab": vocab.itos,
                                    "epoch": epoch, "global_step": global_step, "val": val_m, "a7x_holdout": a7x_m},
                                   out_dir / "best.pt")
                    vol.commit()

        # End-of-epoch evaluation & checkpoint
        elapsed = time.time() - t0
        tok_s = tokens_seen / max(1e-3, elapsed)
        val_m = _evaluate_loader(net, val_loader, vocab, device) if val_loader else None
        a7x_m = _evaluate_loader(net, a7x_loader, vocab, device)
        row = {
            "epoch": epoch, "step": global_step, "lr": round(opt.param_groups[0]["lr"], 6),
            "train_loss": round(ep_loss / max(1, ep_toks), 4),
            "val": val_m, "a7x_holdout": a7x_m,
            "tokens_seen": tokens_seen, "tok_per_s": int(tok_s), "elapsed_s": round(elapsed, 1),
        }
        history.append(row)
        print(
            f"  [{stage_name}] END ep {epoch}/{epochs} step {global_step}/{total_steps} "
            f"train={row['train_loss']:.4f} "
            f"val={val_m['nll'] if val_m else None} "
            f"a7x={a7x_m['nll']:.4f}(fret={a7x_m['fret_nll']:.4f}) "
            f"{int(tok_s/1000)}k tok/s ({elapsed:.0f}s)",
            flush=True,
        )

        def _export_state() -> dict:
            return model.merge_lora_state_dict(net) if lora_rank > 0 else {k: v.detach().cpu() for k, v in net.state_dict().items()}

        ckpt_payload = {
            "cfg": cfg.to_dict(), "model": _export_state(), "vocab": vocab.itos,
            "epoch": epoch, "global_step": global_step, "best_val": best_val,
            "val": val_m, "a7x_holdout": a7x_m, "history": history,
        }
        torch.save(ckpt_payload, latest_path)
        if select_by_val and val_m is not None:
            if val_m["nll"] < best_val:
                best_val = val_m["nll"]
                ckpt_payload["best_val"] = best_val
                torch.save(ckpt_payload, out_dir / "best.pt")
        else:
            # For Stage 3 (no separate non-A7X val split), save periodic epochs & final as best.pt
            torch.save(ckpt_payload, out_dir / "best.pt")
        vol.commit()

    summary = {
        "stage": stage_name,
        "run": run,
        "params": n_params,
        "train_items": len(train_items),
        "train_windows": len(train_windows),
        "epochs": epochs,
        "tokens_seen": tokens_seen,
        "elapsed_s": round(time.time() - t0, 1),
        "best_val": best_val if best_val < float("inf") else None,
        "init_val": init_val,
        "init_a7x_holdout": init_a7x,
        "final": history[-1] if history else None,
        "history": history,
    }
    (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
    vol.commit()
    return summary


# ---------------------------------------------------------------- Modal entrypoints

@app.function(image=image, gpu="L40S", cpu=6, memory=32768, volumes={DATA_DIR: vol}, timeout=4 * HOURS)
def run_stage1(
    run: str = "v2",
    epochs: int = 5,
    batch_size: int = 48,
    grad_accum: int = 2,
    lr: float = 5e-4,
    seed: int = 42,
    overwrite: bool = False,
) -> dict:
    vol.reload()
    train_items = _load_shards(Path(CORPUS_DIR) / "stage1", "train")
    val_items = _load_shards(Path(CORPUS_DIR) / "stage1", "val")
    a7x_holdout = _load_shards(Path(CORPUS_DIR) / "stage3", "holdout")
    return _run_training(
        stage_name="stage1",
        run=run,
        train_items=train_items,
        val_items=val_items,
        a7x_holdout_items=a7x_holdout,
        init_ckpt=None,
        epochs=epochs,
        batch_size=batch_size,
        grad_accum=grad_accum,
        lr=lr,
        weight_decay=0.05,
        dropout=0.10,
        label_smoothing=0.02,
        window_bars=16,
        stride=12,
        nearby_repeat=1,
        backing_drop_prob=0.25,
        max_len=1024,
        seed=seed,
        eval_every_steps=500,
        select_by_val=True,
        overwrite=overwrite,
        force_role=None,
        a7x_eval_style="<STYLE:METAL>",
    )


@app.function(image=image, gpu="L40S", cpu=6, memory=32768, volumes={DATA_DIR: vol}, timeout=2 * HOURS)
def run_stage2(
    run: str = "v2",
    epochs: int = 6,
    batch_size: int = 48,
    grad_accum: int = 2,
    lr: float = 1e-4,
    nearby_repeat: int = 2,
    lora_rank: int = 0,
    seed: int = 42,
    overwrite: bool = False,
) -> dict:
    vol.reload()
    train_items = _load_shards(Path(CORPUS_DIR) / "stage2", "train")
    val_items = _load_shards(Path(CORPUS_DIR) / "stage2", "val")
    a7x_holdout = _load_shards(Path(CORPUS_DIR) / "stage3", "holdout")
    init_ckpt = Path(RUNS_DIR) / run / "stage1" / "best.pt"
    return _run_training(
        stage_name="stage2",
        run=run,
        train_items=train_items,
        val_items=val_items,
        a7x_holdout_items=a7x_holdout,
        init_ckpt=init_ckpt,
        epochs=epochs,
        batch_size=batch_size,
        grad_accum=grad_accum,
        lr=lr,
        weight_decay=0.06,
        dropout=0.12,
        label_smoothing=0.03,
        window_bars=16,
        stride=6,
        nearby_repeat=nearby_repeat,
        backing_drop_prob=0.0,
        max_len=1024,
        seed=seed,
        eval_every_steps=0,
        select_by_val=True,
        overwrite=overwrite,
        lora_rank=lora_rank,
        filter_active_solos=True,
        force_role="<ROLE:SOLO>",
        a7x_eval_style="<STYLE:METAL>",
    )


@app.function(image=image, gpu="L40S", cpu=4, memory=16384, volumes={DATA_DIR: vol}, timeout=1 * HOURS)
def run_stage3(
    run: str = "v2",
    epochs: int = 12,
    batch_size: int = 16,
    grad_accum: int = 1,
    lr: float = 1.5e-4,
    lora_rank: int = 16,
    replay_metal: int = 25,
    seed: int = 42,
    overwrite: bool = False,
) -> dict:
    vol.reload()
    a7x_train = _load_shards(Path(CORPUS_DIR) / "stage3", "train")
    a7x_holdout = _load_shards(Path(CORPUS_DIR) / "stage3", "holdout")
    # Mix a small slice of nearby-metal Stage 2 solos (<STYLE:METAL>) as contrast replay against <STYLE:A7X>
    train_items = list(a7x_train)
    if replay_metal > 0:
        s2_train = _load_shards(Path(CORPUS_DIR) / "stage2", "train")
        metal_pool = [it for it in s2_train if it.get("nearby", False)]
        rng = random.Random(seed)
        rng.shuffle(metal_pool)
        train_items.extend(metal_pool[:replay_metal])
    init_ckpt = Path(RUNS_DIR) / run / "stage2" / "best.pt"
    return _run_training(
        stage_name="stage3",
        run=run,
        train_items=train_items,
        val_items=[],
        a7x_holdout_items=a7x_holdout,
        init_ckpt=init_ckpt,
        epochs=epochs,
        batch_size=batch_size,
        grad_accum=grad_accum,
        lr=lr,
        weight_decay=0.08,
        dropout=0.15,
        label_smoothing=0.05,
        window_bars=12,
        stride=3,
        nearby_repeat=1,
        backing_drop_prob=0.0,
        max_len=1024,
        seed=seed,
        eval_every_steps=0,
        select_by_val=False,
        overwrite=overwrite,
        lora_rank=lora_rank,
        filter_active_solos=True,
        force_role="<ROLE:SOLO>",
        a7x_eval_style="<STYLE:A7X>",
    )


@app.function(image=image, gpu="L40S", cpu=4, memory=16384, volumes={DATA_DIR: vol}, timeout=30 * 60)
def run_generate_holdout(
    run: str = "v2",
    stage: str = "stage3",
    num_candidates: int = 16,
    temperature: float = 0.92,
    top_p: float = 0.93,
    seed: int = 100,
    backing_tex_map: dict[str, str] | None = None,
) -> dict:
    """Fast GPU best-of-N solo generation + musicality reranking for all held-out A7X songs."""
    from fractions import Fraction
    import torch
    import guitar_tok
    import model
    import tabtex

    vol.reload()
    device = torch.device("cuda")
    vocab = guitar_tok.LeadVocab()
    ckpt_path = Path(RUNS_DIR) / run / stage / "best.pt"
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = model.ModelConfig.from_dict(ckpt["cfg"])
    net = model.GuitarSoloTransformer(cfg).to(device)
    net.load_state_dict(ckpt["model"])
    net.eval()

    style_tok = "<STYLE:A7X>" if stage == "stage3" else "<STYLE:METAL>"
    out_results: dict[str, dict] = {}

    for example_name, backing_tex in sorted((backing_tex_map or {}).items()):
        backing_song = tabtex.decode(backing_tex)
        bar_lengths = [Fraction(h.length) for h in backing_song.measureHeaders]
        lead_tuning = guitar_tok.infer_lead_tuning(backing_song)
        chroma_shift = 64 - lead_tuning[0]
        bar_feats = guitar_tok.extract_backing_features(backing_song, chroma_shift=chroma_shift)

        # Pick density naturally from backing tempo (or sweep MED & FAST across candidates!)
        tempo = int(backing_song.tempo or 120)
        dens_cycle = (
            ["<DENS:MED>", "<DENS:MED>", "<DENS:FAST>", "<DENS:SLOW>"]
            if tempo < 95
            else ["<DENS:FAST>", "<DENS:FAST>", "<DENS:MED>"]
        )

        # 1. Single raw unconstrained check (diagnostic)
        raw_prefix = [vocab.role_ids["<ROLE:SOLO>"], vocab.dens_ids[dens_cycle[0]], vocab.style_ids[style_tok]]
        raw_bars = model.generate_lead_bars(
            net, bar_feats, bar_lengths, vocab,
            prefix_tokens=raw_prefix, grammar_guided=False,
            temperature=temperature, top_p=top_p, seed=seed,
            no_bar0_rest=False, anti_loop_penalty=0.0, device=device,
        )
        raw_tex, raw_diag = guitar_tok.build_lead_tex(
            backing_song, raw_bars, vocab, track_name="Generated Lead (Raw)", tuning=lead_tuning
        )
        raw_eval = guitar_tok.evaluate_generated_lead(raw_tex, backing_song, raw_diag["syntax_issues"])

        # 2. Best-of-N guided candidates (zero peeking at ground truth!)
        candidates = []
        for ci in range(num_candidates):
            dtok = dens_cycle[ci % len(dens_cycle)]
            pref = [vocab.role_ids["<ROLE:SOLO>"], vocab.dens_ids[dtok], vocab.style_ids[style_tok]]
            temp_c = temperature + (0.06 if ci % 2 == 1 else -0.04)
            bars_c, lp_c = model.generate_lead_bars(
                net, bar_feats, bar_lengths, vocab,
                prefix_tokens=pref, grammar_guided=True,
                temperature=temp_c, top_p=top_p, seed=seed + ci * 17,
                device=device, return_logprob=True,
            )
            sc, det = model.score_solo_candidate(bars_c, backing_song, lead_tuning, vocab, lp_c)
            det["dens"] = dtok
            det["cand_idx"] = ci
            candidates.append((sc, det, bars_c))

        candidates.sort(key=lambda x: x[0], reverse=True)
        best_sc, best_det, best_bars = candidates[0]
        best_tex, best_diag = guitar_tok.build_lead_tex(
            backing_song, best_bars, vocab, track_name="Generated Lead", tuning=lead_tuning
        )
        best_eval = guitar_tok.evaluate_generated_lead(best_tex, backing_song, best_diag["syntax_issues"])

        print(
            f"  [GEN {example_name}] raw_exact={raw_eval['exact_duration_bars']}/{raw_eval['expected_bars']}  "
            f"best_of_{num_candidates} score={best_sc:.2f} dens={best_det['dens']} "
            f"notes={best_eval['total_notes']} bends={best_eval['bends']} "
            f"uniq_bars={best_det['unique_bar_ratio']:.2f} uniq_durs={best_det['unique_durs']} "
            f"bar_pc={best_eval['in_bar_backing_pc_rate']:.2f} song_pc={best_eval['in_song_backing_pc_rate']:.2f}",
            flush=True,
        )
        out_results[example_name] = {
            "raw_tex": raw_tex,
            "raw_eval": raw_eval,
            "best_tex": best_tex,
            "best_eval": best_eval,
            "best_score_details": best_det,
            "top3_scores": [d for _, d, _ in candidates[:3]],
        }
    return out_results


@app.function(image=image, volumes={DATA_DIR: vol}, timeout=4 * HOURS)
def run_v2_pipeline(
    run: str = "v2",
    s1_epochs: int = 4,
    s2_epochs: int = 6,
    s2_lr: float = 1e-4,
    s3_epochs: int = 12,
    s3_lr: float = 1.5e-4,
    s3_lora: int = 16,
    backing_tex_map: dict[str, str] | None = None,
) -> dict:
    """Server-side orchestrator: Stage 1 (resume) -> Stage 2 -> Stage 3 -> Best-of-16 GPU gen.

    Runs entirely on Modal so laptop sleep/disconnects never interrupt training.
    """
    s1 = run_stage1.remote(run=run, epochs=s1_epochs, overwrite=False)
    s2 = run_stage2.remote(run=run, epochs=s2_epochs, lr=s2_lr, lora_rank=0, overwrite=True)
    s3 = run_stage3.remote(run=run, epochs=s3_epochs, lr=s3_lr, lora_rank=s3_lora, overwrite=True)
    gen = run_generate_holdout.remote(
        run=run, stage="stage3", num_candidates=16, backing_tex_map=backing_tex_map
    )
    vol.reload()
    eval_dir = Path(RUNS_DIR) / run / "eval_best16"
    eval_dir.mkdir(parents=True, exist_ok=True)
    (eval_dir / "gpu-generated.json").write_text(json.dumps(gen, indent=2) + "\n")
    summary = {
        "run": run,
        "stage1": {k: v for k, v in s1.items() if k != "history"},
        "stage2": {k: v for k, v in s2.items() if k != "history"},
        "stage3": {k: v for k, v in s3.items() if k != "history"},
        "generated_examples": sorted(gen.keys()),
    }
    (eval_dir / "pipeline-summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    vol.commit()
    print("\n=== FULL V2 PIPELINE COMPLETE ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    return summary


@app.local_entrypoint()
def main(
    stage: str = "all",
    run: str = "v2",
    s1_epochs: int = 5,
    s2_epochs: int = 6,
    s2_lr: float = 1e-4,
    s2_lora: int = 0,
    s3_epochs: int = 12,
    s3_lr: float = 1.5e-4,
    s3_lora: int = 16,
    overwrite: bool = False,
):
    if stage in ("1", "stage1", "all"):
        res = run_stage1.remote(run=run, epochs=s1_epochs, overwrite=overwrite)
        print("\n=== STAGE 1 DONE ===")
        print(json.dumps({k: v for k, v in res.items() if k != "history"}, indent=2))
    if stage in ("2", "stage2", "all", "23"):
        res = run_stage2.remote(run=run, epochs=s2_epochs, lr=s2_lr, lora_rank=s2_lora, overwrite=overwrite)
        print("\n=== STAGE 2 DONE ===")
        print(json.dumps({k: v for k, v in res.items() if k != "history"}, indent=2))
    if stage in ("3", "stage3", "all", "23"):
        res = run_stage3.remote(run=run, epochs=s3_epochs, lr=s3_lr, lora_rank=s3_lora, overwrite=overwrite)
        print("\n=== STAGE 3 DONE ===")
        print(json.dumps({k: v for k, v in res.items() if k != "history"}, indent=2))
    if stage in ("gen", "generate", "all"):
        a7x_marked = _HERE.parent / "data" / "curated-solos"
        out_dir = _HERE.parent / "outputs" / f"eval-{run}-best16"
        out_dir.mkdir(parents=True, exist_ok=True)
        holdout_examples = [
            "bat-country-21177-74-89",
            "gunslinger-21195-61-70",
            "second-heartbeat-1115-150-166",
            "seize-the-day-21206-51-62",
        ]
        backing_map = {ex: (a7x_marked / ex / "backing-input.tex").read_text() for ex in holdout_examples}
        gen_res = run_generate_holdout.remote(run=run, stage="stage3", num_candidates=16, backing_tex_map=backing_map)
        for ex, data in sorted(gen_res.items()):
            (out_dir / f"{ex}-lead-raw.tex").write_text(data["raw_tex"])
            (out_dir / f"{ex}-lead-generated.tex").write_text(data["best_tex"])
        (out_dir / "gpu-generated.json").write_text(json.dumps(gen_res, indent=2) + "\n")
        print(f"\n=== SAVED BEST-OF-16 GPU GENERATIONS TO {out_dir} ===")
