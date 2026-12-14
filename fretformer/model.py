#!/usr/bin/env python3
"""Modern ~30M bar-conditioned notation Transformer for guitar solo generation.

Architecture:
- Bidirectional Backing Encoder (RMSNorm + SwiGLU) over bars 0..B-1
- Causal Lead Decoder (RoPE self-attention + cross-attention + RMSNorm + SwiGLU)
- Per-token conditioning: current bar embedding + 1-bar lookahead embedding +
  4-beat-slot chroma projection + exact bar-progress embedding
- Native PyTorch SDPA (FlashAttention on GPU in BF16), zero exotic dependencies
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from fractions import Fraction
import math
from pathlib import Path
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

if __package__:
    from . import guitar_tok
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import guitar_tok


@dataclass
class ModelConfig:
    vocab_size: int = 104
    d_model: int = 384
    nhead: int = 6
    enc_layers: int = 3
    dec_layers: int = 10
    dim_ff: int = 1024
    dropout: float = 0.1
    max_bars: int = 64
    max_len: int = 1024

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "ModelConfig":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.float().pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * norm).type_as(x) * self.weight


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, dim_ff: int, dropout: float) -> None:
        super().__init__()
        self.w12 = nn.Linear(d_model, 2 * dim_ff, bias=False)
        self.w3 = nn.Linear(dim_ff, d_model, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.w12(x).chunk(2, dim=-1)
        return self.w3(self.drop(F.silu(a) * b))


def _build_rope_cache(seq_len: int, head_dim: int, device: torch.device, base: float = 10000.0):
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    t = torch.arange(seq_len, device=device).float()
    freqs = torch.outer(t, inv_freq)
    return torch.cos(freqs), torch.sin(freqs)


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [B, H, T, D], cos/sin: [T, D/2]
    d2 = x.shape[-1] // 2
    x1, x2 = x[..., :d2], x[..., d2:]
    c = cos[:x.shape[2]].unsqueeze(0).unsqueeze(0).type_as(x)
    s = sin[:x.shape[2]].unsqueeze(0).unsqueeze(0).type_as(x)
    return torch.cat([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1)


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, nhead: int, dropout: float, use_rope: bool = False) -> None:
        super().__init__()
        assert d_model % nhead == 0
        self.nhead = nhead
        self.head_dim = d_model // nhead
        self.use_rope = use_rope
        self.dropout = dropout
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(
        self,
        q_in: torch.Tensor,
        kv_in: torch.Tensor,
        *,
        is_causal: bool = False,
        key_pad_mask: torch.Tensor | None = None,
        rope_cos: torch.Tensor | None = None,
        rope_sin: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz, t_q, _ = q_in.shape
        t_kv = kv_in.shape[1]
        q = self.q_proj(q_in).view(bsz, t_q, self.nhead, self.head_dim).transpose(1, 2)
        k = self.k_proj(kv_in).view(bsz, t_kv, self.nhead, self.head_dim).transpose(1, 2)
        v = self.v_proj(kv_in).view(bsz, t_kv, self.nhead, self.head_dim).transpose(1, 2)

        if self.use_rope and rope_cos is not None and rope_sin is not None:
            q = _apply_rope(q, rope_cos, rope_sin)
            k = _apply_rope(k, rope_cos, rope_sin)

        attn_mask = None
        if key_pad_mask is not None and bool(key_pad_mask.any()):
            # key_pad_mask: [B, t_kv], True where padded -> mask out (False in bool SDPA mask)
            keep = ~key_pad_mask[:, None, None, :]  # [B, 1, 1, t_kv]
            if is_causal:
                causal = torch.tril(torch.ones((t_q, t_kv), device=q.device, dtype=torch.bool))
                attn_mask = keep & causal[None, None, :, :]
                is_causal = False
            else:
                attn_mask = keep

        p_drop = self.dropout if self.training else 0.0
        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, dropout_p=p_drop, is_causal=is_causal
        )
        out = out.transpose(1, 2).contiguous().view(bsz, t_q, -1)
        return self.o_proj(out)


class EncoderBlock(nn.Module):
    def __init__(self, d_model: int, nhead: int, dim_ff: int, dropout: float) -> None:
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.attn = MultiHeadAttention(d_model, nhead, dropout, use_rope=True)
        self.drop1 = nn.Dropout(dropout)
        self.norm2 = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, dim_ff, dropout)
        self.drop2 = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        pad_mask: torch.Tensor | None,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
    ) -> torch.Tensor:
        h = self.norm1(x)
        x = x + self.drop1(self.attn(h, h, is_causal=False, key_pad_mask=pad_mask, rope_cos=rope_cos, rope_sin=rope_sin))
        x = x + self.drop2(self.ffn(self.norm2(x)))
        return x


class DecoderBlock(nn.Module):
    def __init__(self, d_model: int, nhead: int, dim_ff: int, dropout: float) -> None:
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.self_attn = MultiHeadAttention(d_model, nhead, dropout, use_rope=True)
        self.drop1 = nn.Dropout(dropout)
        self.norm2 = RMSNorm(d_model)
        self.cross_attn = MultiHeadAttention(d_model, nhead, dropout, use_rope=False)
        self.drop2 = nn.Dropout(dropout)
        self.norm3 = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, dim_ff, dropout)
        self.drop3 = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        mem: torch.Tensor,
        mem_pad_mask: torch.Tensor | None,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
    ) -> torch.Tensor:
        h = self.norm1(x)
        x = x + self.drop1(self.self_attn(h, h, is_causal=True, rope_cos=rope_cos, rope_sin=rope_sin))
        x = x + self.drop2(self.cross_attn(self.norm2(x), mem, is_causal=False, key_pad_mask=mem_pad_mask))
        x = x + self.drop3(self.ffn(self.norm3(x)))
        return x


class GuitarSoloTransformer(nn.Module):
    """Bar-conditioned Transformer for Stage 1 pretraining, Stage 2 solos, Stage 3 fine-tuning."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        head_dim = d // cfg.nhead

        # Backing encoder
        self.bar_in = nn.Sequential(
            nn.Linear(guitar_tok.BAR_FEAT_DIM, d),
            RMSNorm(d),
            nn.SiLU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(d, d),
        )
        self.enc_blocks = nn.ModuleList([
            EncoderBlock(d, cfg.nhead, cfg.dim_ff, cfg.dropout) for _ in range(cfg.enc_layers)
        ])
        self.enc_norm = RMSNorm(d)

        # Decoder input embeddings + explicit current-bar, 1-bar-lookahead, slot, progress conditioning
        self.tok_emb = nn.Embedding(cfg.vocab_size, d)
        self.next_bar_proj = nn.Linear(d, d, bias=False)
        self.slot_proj = nn.Linear(guitar_tok.SLOT_FEAT_DIM, d)
        self.prog_proj = nn.Linear(3, d)
        self.in_norm = RMSNorm(d)
        self.in_drop = nn.Dropout(cfg.dropout)

        self.dec_blocks = nn.ModuleList([
            DecoderBlock(d, cfg.nhead, cfg.dim_ff, cfg.dropout) for _ in range(cfg.dec_layers)
        ])
        self.out_norm = RMSNorm(d)
        self.lm_head = nn.Linear(d, cfg.vocab_size, bias=False)
        # Weight tying
        self.lm_head.weight = self.tok_emb.weight

        # Precompute RoPE tables lazily per device
        cos_e, sin_e = _build_rope_cache(cfg.max_bars, head_dim, torch.device("cpu"))
        cos_d, sin_d = _build_rope_cache(cfg.max_len, head_dim, torch.device("cpu"))
        self.register_buffer("rope_enc_cos", cos_e, persistent=False)
        self.register_buffer("rope_enc_sin", sin_e, persistent=False)
        self.register_buffer("rope_dec_cos", cos_d, persistent=False)
        self.register_buffer("rope_dec_sin", sin_d, persistent=False)

        self.apply(self._init_weights)
        # Scale residual projections by 1/sqrt(2*layers) for stable pretraining
        scale = 1.0 / math.sqrt(2.0 * (cfg.enc_layers + cfg.dec_layers))
        for m in self.modules():
            if isinstance(m, MultiHeadAttention):
                nn.init.normal_(m.o_proj.weight, std=0.02 * scale)
            elif isinstance(m, SwiGLU):
                nn.init.normal_(m.w3.weight, std=0.02 * scale)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def encode_backing(
        self,
        bar_feats: torch.Tensor,
        bar_pad_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = self.bar_in(bar_feats)
        n_bars = x.shape[1]
        if n_bars > self.rope_enc_cos.shape[0]:
            cos, sin = _build_rope_cache(n_bars, self.cfg.d_model // self.cfg.nhead, x.device)
        else:
            cos, sin = self.rope_enc_cos, self.rope_enc_sin
        for blk in self.enc_blocks:
            x = blk(x, bar_pad_mask, cos, sin)
        return self.enc_norm(x)

    def decode_with_memory(
        self,
        mem: torch.Tensor,
        bar_feats: torch.Tensor,
        bar_pad_mask: torch.Tensor | None,
        inp_tokens: torch.Tensor,
        inp_bar_ids: torch.Tensor,
        inp_slot_ids: torch.Tensor,
        inp_prog: torch.Tensor,
    ) -> torch.Tensor:
        bsz, seq_len = inp_tokens.shape
        n_bars = bar_feats.shape[1]
        b_idx = torch.arange(bsz, device=inp_tokens.device).unsqueeze(1).expand(bsz, seq_len)

        # Current bar + 1-bar lookahead (clamped to last valid bar in each example)
        if bar_pad_mask is not None:
            valid_last = (~bar_pad_mask).sum(dim=1, keepdim=True).clamp(min=1) - 1
        else:
            valid_last = torch.full((bsz, 1), n_bars - 1, device=inp_tokens.device, dtype=torch.long)
        next_bar_ids = torch.minimum(inp_bar_ids + 1, valid_last)

        cur_bar_mem = mem[b_idx, inp_bar_ids]
        next_bar_mem = mem[b_idx, next_bar_ids]
        slot_feats = guitar_tok.slots_from_bar_feats(bar_feats)
        cur_slot = slot_feats[b_idx, inp_bar_ids, inp_slot_ids]

        x = (
            self.tok_emb(inp_tokens)
            + cur_bar_mem
            + self.next_bar_proj(next_bar_mem)
            + self.slot_proj(cur_slot)
            + self.prog_proj(inp_prog)
        )
        x = self.in_drop(self.in_norm(x))

        if seq_len > self.rope_dec_cos.shape[0]:
            cos, sin = _build_rope_cache(seq_len, self.cfg.d_model // self.cfg.nhead, x.device)
        else:
            cos, sin = self.rope_dec_cos, self.rope_dec_sin

        for blk in self.dec_blocks:
            x = blk(x, mem, bar_pad_mask, cos, sin)
        return self.lm_head(self.out_norm(x))

    def forward(
        self,
        bar_feats: torch.Tensor,
        bar_pad_mask: torch.Tensor | None,
        inp_tokens: torch.Tensor,
        inp_bar_ids: torch.Tensor,
        inp_slot_ids: torch.Tensor,
        inp_prog: torch.Tensor,
    ) -> torch.Tensor:
        mem = self.encode_backing(bar_feats, bar_pad_mask)
        return self.decode_with_memory(
            mem, bar_feats, bar_pad_mask, inp_tokens, inp_bar_ids, inp_slot_ids, inp_prog
        )


class LoRALinear(nn.Module):
    """Lightweight rank-r LoRA wrapper over nn.Linear (merges cleanly back to nn.Linear)."""

    def __init__(self, base: nn.Linear, rank: int = 16, alpha: float = 32.0, dropout: float = 0.05) -> None:
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.rank = rank
        self.scale = alpha / rank
        self.drop = nn.Dropout(dropout)
        self.lora_a = nn.Parameter(torch.empty(rank, base.in_features))
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + (self.drop(x) @ self.lora_a.t() @ self.lora_b.t()) * self.scale

    def merged_linear(self) -> nn.Linear:
        merged = nn.Linear(
            self.base.in_features, self.base.out_features,
            bias=self.base.bias is not None, device=self.base.weight.device, dtype=self.base.weight.dtype,
        )
        with torch.no_grad():
            delta = (self.lora_b @ self.lora_a) * self.scale
            merged.weight.copy_(self.base.weight + delta.to(self.base.weight.dtype))
            if self.base.bias is not None and merged.bias is not None:
                merged.bias.copy_(self.base.bias)
        return merged


def inject_lora(net: nn.Module, rank: int = 16, alpha: float = 32.0, dropout: float = 0.05, train_head: bool = True) -> int:
    """Freeze base weights and inject LoRA adapters into all attention & FFN projections."""
    for p in net.parameters():
        p.requires_grad = False
    target_names = {"q_proj", "k_proj", "v_proj", "o_proj", "w12", "w3", "next_bar_proj", "slot_proj"}
    for module in net.modules():
        for name, child in list(module.named_children()):
            if name in target_names and isinstance(child, nn.Linear):
                setattr(module, name, LoRALinear(child, rank=rank, alpha=alpha, dropout=dropout))
    if train_head and hasattr(net, "tok_emb"):
        net.tok_emb.weight.requires_grad = True
    return sum(p.numel() for p in net.parameters() if p.requires_grad)


def merge_lora_state_dict(net: nn.Module) -> dict[str, torch.Tensor]:
    """Return a clean base-model state_dict with all LoRA adapters folded into nn.Linear weights."""
    raw = net.state_dict()
    merged: dict[str, torch.Tensor] = {}
    # Find all LoRA module prefixes
    lora_prefixes = {k[:-7] for k in raw if k.endswith(".lora_a")}
    for k, v in raw.items():
        matched = False
        for pref in lora_prefixes:
            if k.startswith(pref + "."):
                matched = True
                break
        if not matched:
            merged[k] = v.detach().cpu()
    for pref in lora_prefixes:
        # Resolve module to read scale
        mod = net
        for part in pref.split("."):
            mod = getattr(mod, part)
        w = raw[f"{pref}.base.weight"].float() + (raw[f"{pref}.lora_b"].float() @ raw[f"{pref}.lora_a"].float()) * mod.scale
        merged[f"{pref}.weight"] = w.to(raw[f"{pref}.base.weight"].dtype).cpu()
        if f"{pref}.base.bias" in raw:
            merged[f"{pref}.bias"] = raw[f"{pref}.base.bias"].detach().cpu()
    return merged


# ---------------------------------------------------------------- generation

def _sample_from_logits(
    logits: torch.Tensor,
    allowed_ids: list[int] | None,
    temperature: float,
    top_p: float,
    gen: torch.Generator,
) -> int:
    work = logits.float().clone()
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


@torch.no_grad()
def generate_lead_bars(
    model: GuitarSoloTransformer,
    bar_feats: torch.Tensor,       # [n_bars, BAR_FEAT_DIM]
    bar_lengths: list[Fraction],
    vocab: guitar_tok.LeadVocab,
    *,
    prefix_tokens: list[int] | None = None,
    grammar_guided: bool = True,
    temperature: float = 0.88,
    top_p: float = 0.92,
    seed: int = 123,
    context_bars: int = 12,
    no_bar0_rest: bool = True,
    anti_loop_penalty: float = 1.8,
    device: torch.device | None = None,
    return_logprob: bool = False,
) -> list[list[int]] | tuple[list[list[int]], float]:
    """Generate a full lead track bar-by-bar using ONLY backing features + optional control prefix."""
    model.eval()
    dev = device or next(model.parameters()).device
    gen = torch.Generator(device=dev).manual_seed(seed)
    n_bars = bar_feats.shape[0]
    generated_bars: list[list[int]] = []
    ringing_strings: set[int] = set()
    recent_bends = 0
    total_lp = 0.0
    total_steps = 0

    for bi in range(n_bars):
        ctx_start = max(0, bi - (context_bars - 1))
        ctx_end = min(n_bars, max(ctx_start + context_bars, bi + 4))
        local_bi = bi - ctx_start

        bf = bar_feats[ctx_start:ctx_end].unsqueeze(0).to(dev, dtype=torch.float32)
        mem = model.encode_backing(bf, None)

        prev_bars = generated_bars[ctx_start:bi]
        toks, bids, sids, progs = guitar_tok.build_token_alignment(
            prev_bars, bar_lengths[ctx_start:bi], vocab, prefix_tokens=prefix_tokens
        )
        toks, bids, sids, progs = toks[:-1], bids[:-1], sids[:-1], progs[:-1]

        cur_bar: list[int] = [vocab.bar_id]
        toks.append(vocab.bar_id)
        bids.append(local_bi)
        sids.append(0)
        progs.append([0.0, 1.0, 0.0])

        bar_len = bar_lengths[bi]
        elapsed = Fraction(0)
        state = "EXPECT_DUR"
        beat_strings: set[int] = set()
        beat_frets: list[int] = []
        beat_fx_used: set[int] = set()
        cur_string: int | None = None
        tuplet_rem: tuple[int, int, int] | None = None
        next_ringing: set[int] = set()
        recent_beat_sigs: list[tuple[int, ...]] = []
        cur_beat_sig: list[int] = []
        beat_had_bend = False

        for _ in range(256):
            if len(toks) >= model.cfg.max_len:
                # Always preserve BOS + control prefix tokens at start of sequence!
                head_n = 1 + (len(prefix_tokens) if prefix_tokens else 0)
                tail_n = model.cfg.max_len - 1 - head_n
                toks = toks[:head_n] + toks[-tail_n:]
                bids = bids[:head_n] + bids[-tail_n:]
                sids = sids[:head_n] + sids[-tail_n:]
                progs = progs[:head_n] + progs[-tail_n:]

            inp_t = torch.tensor([toks], dtype=torch.long, device=dev)
            bid_t = torch.tensor([bids], dtype=torch.long, device=dev)
            sid_t = torch.tensor([sids], dtype=torch.long, device=dev)
            prog_t = torch.tensor([progs], dtype=torch.float32, device=dev)

            logits = model.decode_with_memory(mem, bf, None, inp_t, bid_t, sid_t, prog_t)[0, -1]

            # Anti-loop & anti-bend-spam penalties in grammar-guided solo mode
            if grammar_guided and anti_loop_penalty > 0.0:
                pos_in_bar = len(cur_bar)
                # Penalize exact copy of ANY earlier bar (catches 1-bar, 2-bar, and 4-bar loops!)
                for prev_bar in generated_bars:
                    if pos_in_bar < len(prev_bar) and cur_bar == prev_bar[:pos_in_bar]:
                        dup_tok = prev_bar[pos_in_bar]
                        if (
                            vocab.fret_min_id <= dup_tok <= vocab.fret_max_id
                            or dup_tok == vocab.rest_id
                            or dup_tok in vocab.dur_ticks_by_id
                        ):
                            logits = logits.clone()
                            logits[dup_tok] -= anti_loop_penalty
                # Penalize repeating the exact same beat > 2 times consecutively
                if (
                    state == "EXPECT_FRET"
                    and len(recent_beat_sigs) >= 2
                    and recent_beat_sigs[-1] == recent_beat_sigs[-2]
                ):
                    rep_frets = [t for t in recent_beat_sigs[-1] if vocab.fret_min_id <= t <= vocab.fret_max_id]
                    if rep_frets:
                        logits = logits.clone()
                        for rf in rep_frets:
                            logits[rf] -= anti_loop_penalty * 1.1
                # Penalize bend spam (>2 bent notes in a row)
                if state == "AFTER_NOTE" and recent_bends >= 2:
                    logits = logits.clone()
                    for bid_fx in vocab.bend_ids:
                        logits[bid_fx] -= anti_loop_penalty * 1.5

            allowed: list[int] | None = None
            if grammar_guided:
                rem = bar_len - elapsed
                if state == "EXPECT_DUR":
                    if rem <= 0:
                        allowed = [vocab.eob_id]
                    elif tuplet_rem is not None:
                        t_val, t_ent, _ = tuplet_rem
                        allowed = [vocab.stoi[guitar_tok.duration_token(t_val, False, t_ent)]]
                    else:
                        fit = []
                        for tid in vocab.dur_ids:
                            val, dotted, tup = guitar_tok.parse_duration_token(vocab.itos[tid])
                            dt = vocab.dur_ticks_by_id[tid]
                            if (tup == 1 and dt <= rem) or (tup != 1 and dt * tup <= rem):
                                fit.append(tid)
                        allowed = fit or [vocab.eob_id]
                elif state == "EXPECT_NOTE_OR_REST":
                    if no_bar0_rest and (bi == 0 and elapsed == bar_len):
                        allowed = list(vocab.str_ids)
                    elif no_bar0_rest and elapsed == bar_len and len(generated_bars) >= 1 and len(generated_bars[-1]) == 4 and generated_bars[-1][2] == vocab.rest_id:
                        allowed = list(vocab.str_ids)
                    else:
                        allowed = [vocab.rest_id, *vocab.str_ids]
                elif state == "EXPECT_FRET":
                    allowed = []
                    for fid in vocab.fret_num_ids:
                        fnum = fid - vocab.fret_min_id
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
                    has_grace = bool(beat_fx_used & vocab.grace_ids)
                    allowed = []
                    if len(beat_fx_used) < 3:
                        allowed = [
                            tid for tid in vocab.fx_ids
                            if tid not in beat_fx_used
                            and not (has_bend and tid in vocab.bend_ids)
                            and not (has_slide and tid in vocab.slide_ids)
                            and not (has_grace and tid in vocab.grace_ids)
                        ]
                    if len(beat_strings) < 2:
                        allowed += [sid for sid in vocab.str_ids if int(vocab.itos[sid][4:]) not in beat_strings]
                    if rem <= 0:
                        allowed.append(vocab.eob_id)
                    elif tuplet_rem is not None:
                        t_val, t_ent, _ = tuplet_rem
                        allowed.append(vocab.stoi[guitar_tok.duration_token(t_val, False, t_ent)])
                    else:
                        for tid in vocab.dur_ids:
                            val, dotted, tup = guitar_tok.parse_duration_token(vocab.itos[tid])
                            dt = vocab.dur_ticks_by_id[tid]
                            if (tup == 1 and dt <= rem) or (tup != 1 and dt * tup <= rem):
                                allowed.append(tid)
            else:
                disallowed = {vocab.pad_id, vocab.bos_id, vocab.bar_id, *vocab.control_ids}
                allowed = [i for i in range(len(vocab)) if i not in disallowed]

            nxt = _sample_from_logits(logits, allowed, temperature, top_p, gen)
            log_probs = F.log_softmax(logits.float(), dim=-1)
            total_lp += float(log_probs[nxt].item())
            total_steps += 1
            cur_bar.append(nxt)

            if nxt in (vocab.eob_id, vocab.eos_id):
                if state == "AFTER_NOTE":
                    ringing_strings = next_ringing
                break

            tok_str = vocab.itos[nxt]
            if tok_str.startswith("DUR:"):
                if cur_beat_sig:
                    recent_beat_sigs.append(tuple(cur_beat_sig))
                    recent_bends = recent_bends + 1 if beat_had_bend else 0
                cur_beat_sig = [nxt]
                beat_had_bend = False
                if state == "AFTER_NOTE":
                    ringing_strings = next_ringing
                val, dotted, tup = guitar_tok.parse_duration_token(tok_str)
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
                recent_bends = 0
                state = "EXPECT_DUR"
            elif tok_str.startswith("STR:"):
                cur_beat_sig.append(nxt)
                cur_string = int(tok_str[4:])
                beat_strings.add(cur_string)
                beat_fx_used = set()
                state = "EXPECT_FRET"
            elif tok_str.startswith("FRET:"):
                cur_beat_sig.append(nxt)
                f_raw = tok_str[5:]
                if f_raw.isdigit():
                    beat_frets.append(int(f_raw))
                    if cur_string is not None:
                        next_ringing.add(cur_string)
                elif f_raw == "TIE" and cur_string is not None:
                    next_ringing.add(cur_string)
                state = "AFTER_NOTE"
            elif tok_str.startswith("FX:") or tok_str.startswith("BE:") or tok_str.startswith("GR:"):
                beat_fx_used.add(nxt)
                if nxt in vocab.bend_ids:
                    beat_had_bend = True
                state = "AFTER_NOTE"

            frac = float(min(Fraction(1), elapsed / bar_len)) if bar_len > 0 else 0.0
            rem_f = max(0.0, 1.0 - frac)
            slot = min(guitar_tok.BACKING_SLOTS - 1, int(guitar_tok.BACKING_SLOTS * frac))
            at_end = 1.0 if elapsed >= bar_len else 0.0
            toks.append(nxt)
            bids.append(local_bi)
            sids.append(slot)
            progs.append([frac, rem_f, at_end])

        if cur_bar[-1] != vocab.eob_id:
            cur_bar.append(vocab.eob_id)
        generated_bars.append(cur_bar)

    mean_lp = total_lp / max(1, total_steps)
    return (generated_bars, mean_lp) if return_logprob else generated_bars


def score_solo_candidate(
    bars: list[list[int]],
    backing_song,
    lead_tuning: list[int],
    vocab: guitar_tok.LeadVocab,
    mean_logprob: float,
) -> tuple[float, dict]:
    """Backing-only musicality + fluency score for best-of-N solo selection (never sees target!)."""
    lead_tex, diag = guitar_tok.build_lead_tex(backing_song, bars, vocab, tuning=lead_tuning)
    ev = guitar_tok.evaluate_generated_lead(lead_tex, backing_song, diag["syntax_issues"])
    if not ev.get("playable_notation", False):
        return -1e9, {"playable": False}

    n_bars = max(1, len(bars))
    # 1. Bar uniqueness & anti-repetition
    unique_bar_ratio = len({tuple(b) for b in bars}) / n_bars
    dur_set = set(vocab.dur_ids)
    all_durs = [t for b in bars for t in b if t in dur_set]
    dur_counts = {}
    for d in all_durs:
        dur_counts[d] = dur_counts.get(d, 0) + 1
    top_dur_share = max(dur_counts.values()) / max(1, len(all_durs)) if dur_counts else 1.0
    unique_durs = len(dur_counts)

    # 2. Pitch variety & expressive balance
    fretted = max(1, ev["fretted_notes"])
    bend_rate = ev["bends"] / fretted
    expr_rate = (ev["bends"] + ev["vibratos"] + ev["slides"] + ev["hammers"]) / fretted
    notes_per_bar = ev["total_notes"] / n_bars

    # Target realistic solo ranges (penalize bend spam >0.32, monotone duration >0.72, low pitch diversity)
    bend_pen = max(0.0, bend_rate - 0.30) * 6.0
    mono_dur_pen = max(0.0, top_dur_share - 0.65) * 4.0
    sparse_pen = max(0.0, 4.5 - notes_per_bar) * 0.4 + max(0.0, notes_per_bar - 22.0) * 0.2
    pitch_bonus = min(1.0, ev["unique_pitches"] / 12.0)
    dur_bonus = min(1.0, unique_durs / 5.0)
    expr_bonus = min(1.0, expr_rate / 0.28)
    strings_bonus = min(1.0, len(ev["strings_used"]) / 3.0)

    score = (
        2.5 * ev["in_bar_backing_pc_rate"]
        + 2.0 * ev["in_song_backing_pc_rate"]
        + 2.2 * unique_bar_ratio
        + 1.0 * pitch_bonus
        + 0.9 * dur_bonus
        + 0.8 * expr_bonus
        + 0.5 * strings_bonus
        + 0.6 * mean_logprob
        - bend_pen
        - mono_dur_pen
        - sparse_pen
    )
    details = {
        "score": round(score, 4),
        "in_bar_pc": ev["in_bar_backing_pc_rate"],
        "in_song_pc": ev["in_song_backing_pc_rate"],
        "unique_bar_ratio": round(unique_bar_ratio, 3),
        "unique_pitches": ev["unique_pitches"],
        "unique_durs": unique_durs,
        "top_dur_share": round(top_dur_share, 3),
        "notes_per_bar": round(notes_per_bar, 2),
        "bend_rate": round(bend_rate, 3),
        "expr_rate": round(expr_rate, 3),
        "mean_logprob": round(mean_logprob, 3),
    }
    return score, details
