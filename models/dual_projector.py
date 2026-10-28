from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from ocr_to_qwen.utils.layer_mapping import build_layer_mapping
from ocr_to_qwen.utils.token_alignment import (
    AlignmentResult,
    build_char_span_overlap_alignment,
    build_proportional_alignment,
    pool_aligned_kv,
)


PastKV = List[Tuple[torch.Tensor, torch.Tensor]]  # per-layer: (k, v) each (B, H, S, D)


def projector_dtype_from_cfg(model_cfg: Dict[str, object]) -> torch.dtype:
    """
    Projector parameter dtype (independent of the frozen models' dtype).

    Default fp32: AdamW updates at lr ~1e-5..1e-4 are below bf16 resolution for most
    weights (bf16 relative eps ~4e-3), so bf16 parameters silently stop updating.
    The projector output is cast back to the Qwen cache dtype in build_final_past.
    """
    name = str(model_cfg.get("projector_dtype", "fp32")).lower()
    if name in ("bf16", "bfloat16"):
        return torch.bfloat16
    if name in ("fp16", "float16"):
        return torch.float16
    return torch.float32


VISUAL_MODES = ("resample", "full")
KEY_SOURCES = ("k", "v")


def visual_projector_kwargs_from_cfg(v_cfg: Dict[str, object], qwen_config) -> Dict[str, object]:
    """
    Extra DeepSeekOCR2ToQwen25DualProjector kwargs from config["model"]["projector"]["params"]["visual_projector"].

      mode       "resample" (default, old checkpoints): P learnable queries pool the M visual tokens.
                 "full": no pooling, every visual token becomes its own prefix position (M varies per image).
      apply_rope default true for "full": rotate the projected prefix K with Qwen's RoPE at positions
                 0..M-1, so the prefix behaves like real tokens that precede the prompt.
      key_source "k" (default): the prefix K is projected from the teacher's cached K, which already
                 carries DeepSeek's RoPE (same content -> different vector at each position).
                 "v": project the prefix K from the teacher's V instead (position-free content).
      shared_trunk false (default): separate key/value MLPs for each of the 48 target layers (~950M params).
                 true: one key MLP and one value MLP shared by all layers (run once per source layer,
                 after a per-source-layer LayerNorm); each target layer keeps its own k_head/v_head.
    """
    mode = str(v_cfg.get("mode", "resample"))
    if mode not in VISUAL_MODES:
        raise ValueError(f"Unsupported visual_projector.mode: {mode} (expected one of {VISUAL_MODES})")
    apply_rope = bool(v_cfg.get("apply_rope", mode == "full"))
    rope_theta = float(getattr(qwen_config, "rope_theta", 10000.0)) if apply_rope else None
    key_source = str(v_cfg.get("key_source", "k"))
    if key_source not in KEY_SOURCES:
        raise ValueError(f"Unsupported visual_projector.key_source: {key_source} (expected one of {KEY_SOURCES})")
    return {
        "visual_mode": mode,
        "visual_rope_theta": rope_theta,
        "visual_key_source": key_source,
        "visual_shared_trunk": bool(v_cfg.get("shared_trunk", False)),
    }


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def _apply_rope_prefix(k: torch.Tensor, theta: float) -> torch.Tensor:
    """
    Qwen2-style RoPE (default, no scaling) on k: (B,H,M,D) at positions 0..M-1.
    Same formula as Qwen2RotaryEmbedding + apply_rotary_pos_emb, computed in fp32.
    """
    D, M = k.shape[-1], k.shape[-2]
    inv_freq = 1.0 / (theta ** (torch.arange(0, D, 2, device=k.device, dtype=torch.float32) / D))
    freqs = torch.outer(torch.arange(M, device=k.device, dtype=torch.float32), inv_freq)  # (M, D/2)
    emb = torch.cat((freqs, freqs), dim=-1)  # (M, D)
    cos, sin = emb.cos().to(k.dtype), emb.sin().to(k.dtype)
    return k * cos + _rotate_half(k) * sin


def _as_past_kv(past_key_values) -> PastKV:
    """
    Normalize HF past_key_values/Cache into a python list[(k,v)].
    """
    if past_key_values is None:
        raise ValueError("past_key_values is None")

    # transformers Cache / DynamicCache
    if hasattr(past_key_values, "key_cache") and hasattr(past_key_values, "value_cache"):
        out: PastKV = []
        for k, v in zip(past_key_values.key_cache, past_key_values.value_cache):
            out.append((k, v))
        return out

    # list/tuple of tuples
    if isinstance(past_key_values, (list, tuple)):
        out = []
        for layer in past_key_values:
            if not (isinstance(layer, (list, tuple)) and len(layer) >= 2):
                raise ValueError("Unsupported past_key_values element type")
            out.append((layer[0], layer[1]))
        return out

    raise ValueError(f"Unsupported past_key_values type: {type(past_key_values)}")


def _select_seq(k: torch.Tensor, v: torch.Tensor, idx: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    # k/v: (B,H,S,D), idx: (S,) bool
    if idx.dtype != torch.bool:
        idx = idx.bool()
    kk = k[:, :, idx, :]
    vv = v[:, :, idx, :]
    return kk, vv


def _cat_seq(a: PastKV, b: PastKV) -> PastKV:
    if len(a) != len(b):
        raise ValueError(f"Layer count mismatch: {len(a)} vs {len(b)}")
    out: PastKV = []
    for (ka, va), (kb, vb) in zip(a, b):
        out.append((torch.cat([ka, kb], dim=2), torch.cat([va, vb], dim=2)))
    return out


class VisualKVPrefixProjector(nn.Module):
    """
    将 DeepSeek-OCR2 visual KV-cache (variable M) -> Qwen visual prefix KV-cache (fixed P).

    实现策略（MVP 友好、可训练）：
    - per-layer: 先把 source (Hs,Ds) flatten 后用 MLP 投影到 target (Ht,Dt) flatten
    - 然后用 learnable queries 对 sequence 维做 cross-attend resampling -> P
    - 最后 reshape 回 (B,Ht,P,Dt)
    """

    def __init__(
        self,
        *,
        num_layers_target: int,
        num_layers_source: int,
        source_num_kv_heads: int,
        source_head_dim: int,
        target_num_kv_heads: int,
        target_head_dim: int,
        num_visual_prefix_tokens: int = 128,
        hidden_dim: int = 1024,
        num_layers: int = 2,
        dropout: float = 0.1,
        mapping: str = "last_aligned",
        dtype: torch.dtype = torch.bfloat16,
        mode: str = "resample",
        rope_theta: Optional[float] = None,
        key_source: str = "k",
        shared_trunk: bool = False,
    ):
        super().__init__()
        if mode not in VISUAL_MODES:
            raise ValueError(f"Unsupported visual mode: {mode}")
        if key_source not in KEY_SOURCES:
            raise ValueError(f"Unsupported key_source: {key_source}")
        self.mode = mode
        self.rope_theta = rope_theta
        self.key_source = key_source
        self.shared_trunk = bool(shared_trunk)
        self.P = int(num_visual_prefix_tokens)
        self.num_layers_target = int(num_layers_target)
        self.num_layers_source = int(num_layers_source)
        self.mapping_name = mapping

        self.source_flat = int(source_num_kv_heads * source_head_dim)
        self.target_flat = int(target_num_kv_heads * target_head_dim)
        self.target_num_kv_heads = int(target_num_kv_heads)
        self.target_head_dim = int(target_head_dim)

        # Projection of source K and V into the target head space: one MLP per target layer, or a
        # single shared trunk (with a per-source-layer input LayerNorm, since the 12 source layers
        # have different KV statistics). Per-target-layer k_head/v_head below exist in both cases.
        n_trunks = 1 if self.shared_trunk else self.num_layers_target
        self.key_proj = nn.ModuleList(
            [self._build_mlp(self.source_flat, self.target_flat, hidden_dim, num_layers, dropout, dtype) for _ in range(n_trunks)]
        )
        self.val_proj = nn.ModuleList(
            [self._build_mlp(self.source_flat, self.target_flat, hidden_dim, num_layers, dropout, dtype) for _ in range(n_trunks)]
        )
        if self.shared_trunk:
            self.key_in_norm = nn.ModuleList([nn.LayerNorm(self.source_flat, dtype=dtype) for _ in range(self.num_layers_source)])
            self.val_in_norm = nn.ModuleList([nn.LayerNorm(self.source_flat, dtype=dtype) for _ in range(self.num_layers_source)])

        # SEPARATE output heads for K and V (per target layer). Fixing the previous bug where
        # K and V were the same tensor — that made every visual-prefix token effectively a
        # single linear combination of source V, which is unrecoverable for Qwen attention.
        # The K head is randomly initialised (each prefix token gets a distinct query-like K).
        # The V head is ZERO-initialised so visual-prefix attention output is 0 at step 0,
        # i.e. Qwen behaves exactly like "no prefix" until projector learns useful V.
        self.k_head = nn.ModuleList(
            [nn.Linear(self.target_flat, self.target_flat, dtype=dtype) for _ in range(self.num_layers_target)]
        )
        self.v_head = nn.ModuleList(
            [nn.Linear(self.target_flat, self.target_flat, dtype=dtype) for _ in range(self.num_layers_target)]
        )
        for lin in self.v_head:
            nn.init.zeros_(lin.weight)
            if lin.bias is not None:
                nn.init.zeros_(lin.bias)

        # resampling queries in target_flat space (so attention happens post-projection).
        # "full" mode keeps all M visual tokens, so it has no queries.
        if self.mode == "resample":
            self.query = nn.Parameter(torch.randn(self.P, self.target_flat, dtype=dtype) * (self.target_flat**-0.5))
            self.attn_ln = nn.LayerNorm(self.target_flat, dtype=dtype)
        self.dropout = nn.Dropout(dropout)

        self.layer_map = build_layer_mapping(mapping, self.num_layers_target, self.num_layers_source)

    @staticmethod
    def _build_mlp(in_dim: int, out_dim: int, hidden_dim: int, num_layers: int, dropout: float, dtype: torch.dtype) -> nn.Sequential:
        layers: List[nn.Module] = []
        if num_layers <= 1:
            return nn.Sequential(nn.Linear(in_dim, out_dim, dtype=dtype))
        layers.append(nn.Linear(in_dim, hidden_dim, dtype=dtype))
        layers.append(nn.GELU())
        layers.append(nn.Dropout(dropout))
        for _ in range(num_layers - 2):
            layers.append(nn.Linear(hidden_dim, hidden_dim, dtype=dtype))
            layers.append(nn.GELU())
            layers.append(nn.Dropout(dropout))
        layers.append(nn.Linear(hidden_dim, out_dim, dtype=dtype))
        return nn.Sequential(*layers)

    def forward(self, source_visual_past: PastKV) -> PastKV:
        # source_visual_past per-layer: (k,v) each (B,Hs,M,Ds)
        if len(source_visual_past) != self.num_layers_source:
            raise ValueError("source_visual_past layer count mismatch")

        out: PastKV = []
        B = source_visual_past[0][0].shape[0]
        device = source_visual_past[0][0].device
        pdtype = self.k_head[0].weight.dtype

        if self.mode == "resample":
            q = self.query.to(device=device)
            q = self.attn_ln(q)  # (P, target_flat)

        trunk_cache: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}  # shared trunk: once per source layer
        for t_layer in range(self.num_layers_target):
            s_layer = self.layer_map[t_layer]
            k_s, v_s = source_visual_past[s_layer]  # (B,Hs,M,Ds)
            B2, Hs, M, Ds = k_s.shape
            assert B2 == B

            if self.shared_trunk and s_layer in trunk_cache:
                k_t, v_t = trunk_cache[s_layer]
            else:
                # Cast frozen-model KV (bf16) to the projector parameter dtype (fp32 by default).
                # key_source="v": the key path reads V too, avoiding DeepSeek's position-rotated K.
                k_src = v_s if self.key_source == "v" else k_s
                k_flat = k_src.transpose(1, 2).contiguous().view(B, M, Hs * Ds).to(pdtype)  # (B,M,source_flat)
                v_flat = v_s.transpose(1, 2).contiguous().view(B, M, Hs * Ds).to(pdtype)
                if self.shared_trunk:
                    k_t = self.key_proj[0](self.key_in_norm[s_layer](k_flat))  # (B,M,target_flat)
                    v_t = self.val_proj[0](self.val_in_norm[s_layer](v_flat))
                    trunk_cache[s_layer] = (k_t, v_t)
                else:
                    k_t = self.key_proj[t_layer](k_flat)  # (B,M,target_flat)
                    v_t = self.val_proj[t_layer](v_flat)

            if self.mode == "resample":
                # cross-attention resampling: P learnable queries pool the M source positions.
                scale = float(self.target_flat) ** -0.5
                attn_logits = torch.einsum("pd,bmd->bpm", q, k_t) * scale  # (B,P,M)
                attn = torch.softmax(attn_logits, dim=-1)
                attn = self.dropout(attn)
                resampled = torch.einsum("bpm,bmd->bpd", attn, v_t)  # (B,P,target_flat)
                k_in, v_in, n_out = resampled, resampled, self.P
            else:
                # full: one prefix position per visual token; K and V keep their own paths.
                k_in, v_in, n_out = k_t, v_t, M

            # SEPARATE K / V projection — K and V MUST not be identical, otherwise
            # Qwen attention loses all expressivity over the visual prefix tokens.
            k_out_flat = self.k_head[t_layer](k_in)  # randomly initialised
            v_out_flat = self.v_head[t_layer](v_in)  # zero-initialised → 0 at step 0

            k_out = k_out_flat.view(B, n_out, self.target_num_kv_heads, self.target_head_dim).transpose(1, 2).contiguous()
            v_out = v_out_flat.view(B, n_out, self.target_num_kv_heads, self.target_head_dim).transpose(1, 2).contiguous()
            if self.rope_theta is not None:
                k_out = _apply_rope_prefix(k_out, self.rope_theta)

            # final: (B,Ht,n_out,Dt)
            out.append((k_out, v_out))

        return out


class TextKVProjector(nn.Module):
    """
    对齐 DeepSeek-OCR2 与 Qwen prompt tokens，并把 source text KV 融合到 Qwen text KV。
    采用 residual 形式：fused = qwen + gate * delta
    """

    def __init__(
        self,
        *,
        num_layers_target: int,
        num_layers_source: int,
        source_num_kv_heads: int,
        source_head_dim: int,
        target_num_kv_heads: int,
        target_head_dim: int,
        hidden_dim: int = 1024,
        num_layers: int = 2,
        dropout: float = 0.1,
        mapping: str = "last_aligned",
        dtype: torch.dtype = torch.bfloat16,
    ):
        super().__init__()
        self.num_layers_target = int(num_layers_target)
        self.num_layers_source = int(num_layers_source)

        self.source_flat = int(source_num_kv_heads * source_head_dim)
        self.target_flat = int(target_num_kv_heads * target_head_dim)
        self.target_num_kv_heads = int(target_num_kv_heads)
        self.target_head_dim = int(target_head_dim)

        self.delta_k = nn.ModuleList(
            [VisualKVPrefixProjector._build_mlp(self.source_flat, self.target_flat, hidden_dim, num_layers, dropout, dtype) for _ in range(self.num_layers_target)]
        )
        self.delta_v = nn.ModuleList(
            [VisualKVPrefixProjector._build_mlp(self.source_flat, self.target_flat, hidden_dim, num_layers, dropout, dtype) for _ in range(self.num_layers_target)]
        )
        # Zero-init the LAST Linear of every delta MLP so that at step 0 dk=dv=0,
        # i.e. fused = qwen at init and the text projector does not corrupt the
        # original Qwen prompt KV before it has learned anything useful.
        for mlp in list(self.delta_k) + list(self.delta_v):
            last_linear: Optional[nn.Linear] = None
            for m in mlp.modules():
                if isinstance(m, nn.Linear):
                    last_linear = m
            if last_linear is not None:
                nn.init.zeros_(last_linear.weight)
                if last_linear.bias is not None:
                    nn.init.zeros_(last_linear.bias)
        # Per-target-layer gate logit, init 0 → sigmoid = 0.5. The zero-init delta alone
        # already makes fused == qwen at step 0; combining it with a near-zero gate
        # (the old sigmoid(-10) ≈ 4.5e-5) scales the delta MLP gradient by 4.5e-5 and
        # gives the gate itself a zero gradient (dL/dgate ∝ delta = 0), so the text
        # projector never trained.
        self.gate = nn.Parameter(torch.zeros(self.num_layers_target, dtype=dtype))

        self.layer_map = build_layer_mapping(mapping, self.num_layers_target, self.num_layers_source)

    def forward(self, qwen_text_past: PastKV, source_text_aligned: PastKV) -> PastKV:
        if len(qwen_text_past) != self.num_layers_target:
            raise ValueError("qwen_text_past layer count mismatch")
        if len(source_text_aligned) != self.num_layers_source:
            raise ValueError("source_text_aligned layer count mismatch")

        g_all = torch.sigmoid(self.gate).to(device=qwen_text_past[0][0].device)
        pdtype = self.gate.dtype
        out: PastKV = []

        for t_layer in range(self.num_layers_target):
            s_layer = self.layer_map[t_layer]
            k_q, v_q = qwen_text_past[t_layer]  # (B,Ht,T,Dt)
            k_s, v_s = source_text_aligned[s_layer]  # (B,Hs,T,Ds)

            B, Ht, T, Dt = k_q.shape
            k_s_flat = k_s.transpose(1, 2).contiguous().view(B, T, -1).to(pdtype)
            v_s_flat = v_s.transpose(1, 2).contiguous().view(B, T, -1).to(pdtype)
            g = g_all[t_layer]

            dk = self.delta_k[t_layer](k_s_flat).view(B, T, Ht, Dt).transpose(1, 2).contiguous()
            dv = self.delta_v[t_layer](v_s_flat).view(B, T, Ht, Dt).transpose(1, 2).contiguous()

            k_f = k_q + g * dk
            v_f = v_q + g * dv
            out.append((k_f, v_f))

        return out


@dataclass
class DualProjectorOutput:
    visual_prefix: PastKV
    text_fused: PastKV
    final_past: PastKV


class DeepSeekOCR2ToQwen25DualProjector(nn.Module):
    """
    Wrapper: visual_projector + text_projector + final cache builder.
    """

    def __init__(
        self,
        *,
        num_layers_target: int,
        num_layers_source: int,
        source_num_kv_heads: int,
        source_head_dim: int,
        target_num_kv_heads: int,
        target_head_dim: int,
        num_visual_prefix_tokens: int = 128,
        enable_visual: bool = True,
        enable_text: bool = True,
        mapping: str = "last_aligned",
        visual_hidden_dim: int = 1024,
        visual_num_layers: int = 2,
        text_hidden_dim: int = 1024,
        text_num_layers: int = 2,
        dropout: float = 0.1,
        dtype: torch.dtype = torch.bfloat16,
        visual_mode: str = "resample",
        visual_rope_theta: Optional[float] = None,
        visual_key_source: str = "k",
        visual_shared_trunk: bool = False,
    ):
        super().__init__()
        self.enable_visual = bool(enable_visual)
        self.enable_text = bool(enable_text)

        self.visual_projector = VisualKVPrefixProjector(
            num_layers_target=num_layers_target,
            num_layers_source=num_layers_source,
            source_num_kv_heads=source_num_kv_heads,
            source_head_dim=source_head_dim,
            target_num_kv_heads=target_num_kv_heads,
            target_head_dim=target_head_dim,
            num_visual_prefix_tokens=num_visual_prefix_tokens,
            hidden_dim=visual_hidden_dim,
            num_layers=visual_num_layers,
            dropout=dropout,
            mapping=mapping,
            dtype=dtype,
            mode=visual_mode,
            rope_theta=visual_rope_theta,
            key_source=visual_key_source,
            shared_trunk=visual_shared_trunk,
        )
        self.text_projector = TextKVProjector(
            num_layers_target=num_layers_target,
            num_layers_source=num_layers_source,
            source_num_kv_heads=source_num_kv_heads,
            source_head_dim=source_head_dim,
            target_num_kv_heads=target_num_kv_heads,
            target_head_dim=target_head_dim,
            hidden_dim=text_hidden_dim,
            num_layers=text_num_layers,
            dropout=dropout,
            mapping=mapping,
            dtype=dtype,
        )

    def prefix_len(self, images_seq_mask: torch.Tensor) -> int:
        """
        Number of visual-prefix positions placed before the Qwen prompt KV for this sample:
        0 without the visual branch, P in "resample" mode, and the number of image tokens M
        (varies with the crop count) in "full" mode.
        """
        if not self.enable_visual:
            return 0
        if self.visual_projector.mode == "resample":
            return int(self.visual_projector.P)
        return int(images_seq_mask.bool().sum().item())

    def qwen_prompt_position_ids(self, length: int, device, prefix_len: int) -> torch.Tensor:
        """
        position_ids for the Qwen prompt prefill: arange(P, P + length), P = prefix_len(images_seq_mask).

        The final cache is [visual_prefix (P) ; prompt KV], and Qwen continues decoding
        at position = cache length. Prompt keys carry RoPE baked in at prefill time, so
        they must be encoded at P..P+length-1; prefilling at 0..length-1 would make every
        query↔prompt relative distance P tokens too large.
        """
        start = int(prefix_len)
        return torch.arange(start, start + int(length), device=device, dtype=torch.long).unsqueeze(0)

    def compute_visual_prefix(self, teacher_past: PastKV, images_seq_mask: torch.Tensor) -> PastKV:
        """Visual-prefix KV (projector dtype) from the teacher KV at image positions."""
        teacher_visual = [_select_seq(k, v, images_seq_mask) for (k, v) in teacher_past]
        return self.visual_projector(teacher_visual)

    def build_final_past(
        self,
        *,
        teacher_past: PastKV,
        qwen_prompt_past: PastKV,
        qwen_tokenizer,
        teacher_tokenizer,
        raw_user_prompt: str,
        images_seq_mask: torch.Tensor,
        teacher_text_positions: Optional[torch.Tensor] = None,
        teacher_text_segment: Optional[str] = None,
        alignment_strategy: str = "char_span_overlap",
        fallback_alignment_strategy: str = "proportional",
        visual_prefix: Optional[PastKV] = None,
    ) -> DualProjectorOutput:
        """
        teacher_past comes from DeepSeek-OCR2 forward(image + prompt) with use_cache=True.
        qwen_prompt_past comes from Qwen forward(prompt) with use_cache=True, prefilled with
        `qwen_prompt_position_ids(...)`.

        teacher_text_positions / teacher_text_segment come from build_deepseek_ocr2_inputs():
        the absolute positions of the prompt-segment tokens in the teacher sequence and the
        exact string that was tokenized for them. They exclude BOS and the "\\n" that
        follows <image>, so source text indices line up with the alignment.

        The returned caches are in the Qwen cache dtype (projector may run in fp32).
        """
        if images_seq_mask.dim() != 1:
            raise ValueError("images_seq_mask must be 1D for a single sample.")
        out_dtype = qwen_prompt_past[0][0].dtype
        P = self.prefix_len(images_seq_mask)
        T = int(qwen_prompt_past[0][0].shape[2])

        # Visual prefix (reuse the one prefill_qwen_prompt already computed, keeping its graph)
        if self.enable_visual:
            if visual_prefix is None:
                visual_prefix = self.compute_visual_prefix(teacher_past, images_seq_mask)
            visual_prefix = [(k.to(teacher_past[0][0].device), v.to(teacher_past[0][0].device)) for (k, v) in visual_prefix]
        else:
            # empty prefix: seq_len=0
            visual_prefix = [(k[:, :, :0, :], v[:, :, :0, :]) for (k, v) in qwen_prompt_past]

        # Text fused
        if self.enable_text:
            if teacher_text_positions is None:
                raise ValueError(
                    "teacher_text_positions is required when the text projector is enabled "
                    "(use the 'text_positions' returned by build_deepseek_ocr2_inputs)."
                )
            pos = teacher_text_positions.to(device=teacher_past[0][0].device, dtype=torch.long)
            teacher_text = [(k.index_select(2, pos), v.index_select(2, pos)) for (k, v) in teacher_past]
            S = int(pos.numel())

            if S == 0:
                text_fused = qwen_prompt_past
            else:
                alignment: Optional[AlignmentResult] = None
                if alignment_strategy == "char_span_overlap":
                    alignment = build_char_span_overlap_alignment(
                        qwen_tokenizer,
                        teacher_tokenizer,
                        raw_user_prompt,
                        source_text=teacher_text_segment,
                        expected_source_len=S,
                    )
                if alignment is None:
                    if fallback_alignment_strategy != "proportional":
                        raise ValueError(f"Unsupported fallback_alignment_strategy: {fallback_alignment_strategy}")
                    # Aligned over the FULL Qwen prompt tokenization (same length as char-span).
                    num_target = len(qwen_tokenizer(raw_user_prompt, add_special_tokens=False)["input_ids"])
                    alignment = build_proportional_alignment(num_target, S)

                # Alignment covers the full Qwen prompt; the prefill holds prompt[:-1] (the last
                # token is the decode kick-start), so trim — or pad in the degenerate case.
                source_text_aligned: PastKV = []
                for k_s, v_s in teacher_text:
                    k_a, v_a = pool_aligned_kv(k_s, v_s, alignment)
                    if k_a.shape[2] > T:
                        k_a = k_a[:, :, :T, :]
                        v_a = v_a[:, :, :T, :]
                    elif k_a.shape[2] < T:
                        pad = T - k_a.shape[2]
                        if k_a.shape[2] == 0:
                            k_a = k_a.new_zeros((k_a.shape[0], k_a.shape[1], T, k_a.shape[3]))
                            v_a = v_a.new_zeros((v_a.shape[0], v_a.shape[1], T, v_a.shape[3]))
                        else:
                            k_a = torch.cat([k_a, k_a[:, :, -1:, :].expand(-1, -1, pad, -1)], dim=2)
                            v_a = torch.cat([v_a, v_a[:, :, -1:, :].expand(-1, -1, pad, -1)], dim=2)
                    source_text_aligned.append((k_a, v_a))

                text_fused = self.text_projector(qwen_prompt_past, source_text_aligned)
        else:
            text_fused = qwen_prompt_past

        visual_prefix = [(k.to(out_dtype), v.to(out_dtype)) for (k, v) in visual_prefix]
        text_fused = [(k.to(out_dtype), v.to(out_dtype)) for (k, v) in text_fused]
        final_past = _cat_seq(visual_prefix, text_fused)

        # Shape validation against the Qwen cache format.
        k_q0 = qwen_prompt_past[0][0]
        if len(final_past) != len(qwen_prompt_past):
            raise ValueError(f"final_past layers {len(final_past)} != qwen layers {len(qwen_prompt_past)}")
        for k, v in final_past:
            if k.shape != v.shape or k.shape[1] != k_q0.shape[1] or k.shape[3] != k_q0.shape[3] or k.shape[2] != P + T:
                raise ValueError(
                    f"final_past shape {tuple(k.shape)} incompatible with Qwen cache "
                    f"(heads={k_q0.shape[1]}, head_dim={k_q0.shape[3]}, seq={P}+{T})"
                )
        return DualProjectorOutput(visual_prefix=visual_prefix, text_fused=text_fused, final_past=final_past)


def prefill_qwen_prompt(
    projector: DeepSeekOCR2ToQwen25DualProjector,
    qwen,
    prompt_ids: torch.Tensor,
    *,
    teacher_past: PastKV,
    images_seq_mask: torch.Tensor,
    prefill_with_visual: bool,
) -> Tuple[PastKV, Optional[PastKV]]:
    """
    Qwen prefill of the prompt ids (prompt[:-1]; the last token is the decode kick-start) at
    positions P..P+L-1, P = projector.prefix_len(images_seq_mask).

    prefill_with_visual=False: the prompt KV is computed without the image (no grad), as before.
    prefill_with_visual=True:  the visual prefix is already in the cache during the prefill, so
        the question tokens attend to the image too. Runs with grad when grad is enabled, so the
        loss also reaches the visual projector through the prompt KV.

    Returns (prompt KV on the projector device, visual prefix to pass to build_final_past or None).
    """
    from transformers.cache_utils import DynamicCache

    base_device = prompt_ids.device
    proj_device = teacher_past[0][0].device
    P = projector.prefix_len(images_seq_mask)

    if prefill_with_visual and P > 0:
        visual_prefix = projector.compute_visual_prefix(teacher_past, images_seq_mask)
        qdtype = next(qwen.parameters()).dtype
        cache = DynamicCache()
        for layer_idx, (k, v) in enumerate(visual_prefix):
            cache.update(k.to(base_device, qdtype), v.to(base_device, qdtype), layer_idx)
        # No position_ids: Qwen continues at cache length P, i.e. positions P..P+L-1.
        out = qwen(input_ids=prompt_ids, past_key_values=cache, use_cache=True, return_dict=True)
        prompt_past = [(k[:, :, P:, :], v[:, :, P:, :]) for (k, v) in _as_past_kv(out.past_key_values)]
    else:
        visual_prefix = None
        with torch.no_grad():
            out = qwen(
                input_ids=prompt_ids,
                position_ids=projector.qwen_prompt_position_ids(prompt_ids.shape[1], base_device, P),
                use_cache=True,
                return_dict=True,
            )
        prompt_past = _as_past_kv(out.past_key_values)

    return [(k.to(proj_device), v.to(proj_device)) for (k, v) in prompt_past], visual_prefix
