from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple, Optional

import torch
from transformers import PreTrainedTokenizerBase


@dataclass
class AlignmentResult:
    """
    Alignment from target tokens (Qwen) to source tokens (DeepSeek-OCR2 text tokens).

    For each target token i, we store a list of (source_index, weight).
    """

    target_to_source: List[List[Tuple[int, float]]]


def _try_offsets(
    tokenizer: PreTrainedTokenizerBase, text: str
) -> Optional[Tuple[List[int], List[Tuple[int, int]]]]:
    """
    Return (input_ids, offsets) if tokenizer supports return_offsets_mapping.
    Offsets are character spans in the original string.
    """
    try:
        out = tokenizer(
            text,
            add_special_tokens=False,
            return_offsets_mapping=True,
        )
        ids = list(out["input_ids"])
        offsets = [(int(a), int(b)) for (a, b) in out["offset_mapping"]]
        if len(ids) != len(offsets):
            return None
        return ids, offsets
    except Exception:
        return None


def build_char_span_overlap_alignment(
    target_tokenizer: PreTrainedTokenizerBase,
    source_tokenizer: PreTrainedTokenizerBase,
    raw_user_prompt: str,
    *,
    source_text: Optional[str] = None,
    expected_source_len: Optional[int] = None,
) -> Optional[AlignmentResult]:
    """
    Build token alignment using character-span overlap.

    `source_text` is the exact string the source model tokenized for its text KV
    (for DeepSeek-OCR2 this is "\\n" + prompt.rstrip(), not the raw prompt). Source
    offsets are computed on it and shifted back into raw_user_prompt coordinates, so
    source indices line up with the source KV positions. If `expected_source_len`
    is given and the re-tokenization length differs, alignment is rejected.

    Returns None if offsets are not available or the texts cannot be matched.
    """
    if source_text is None:
        source_text = raw_user_prompt
    shift = source_text.find(raw_user_prompt.rstrip())
    if shift < 0:
        return None

    t = _try_offsets(target_tokenizer, raw_user_prompt)
    s = _try_offsets(source_tokenizer, source_text)
    if t is None or s is None:
        return None

    _, t_off = t
    s_ids, s_off = s
    if expected_source_len is not None and len(s_ids) != int(expected_source_len):
        return None
    s_off = [(a - shift, b - shift) for (a, b) in s_off]

    target_to_source: List[List[Tuple[int, float]]] = []

    for (ta, tb) in t_off:
        if tb <= ta:
            target_to_source.append([])
            continue
        denom = float(tb - ta)
        overlaps: List[Tuple[int, float]] = []
        for j, (sa, sb) in enumerate(s_off):
            if sb <= sa:
                continue
            inter_a = max(ta, sa)
            inter_b = min(tb, sb)
            if inter_b > inter_a:
                w = float(inter_b - inter_a) / denom
                overlaps.append((j, w))
        # normalize
        if overlaps:
            ssum = sum(w for _, w in overlaps)
            if ssum > 0:
                overlaps = [(j, w / ssum) for (j, w) in overlaps]
        target_to_source.append(overlaps)

    return AlignmentResult(target_to_source=target_to_source)


def build_proportional_alignment(num_target: int, num_source: int) -> AlignmentResult:
    """
    Fallback alignment when char-span alignment is unavailable: map target token i to
    the source span covering the same relative position [i/T, (i+1)/T) of the text.

    (The old decode->reencode fallback produced per-token *local* indices, which can't
    address the source KV sequence, and ended up copying source position 0 everywhere.)
    """
    target_to_source: List[List[Tuple[int, float]]] = []
    if num_target <= 0 or num_source <= 0:
        return AlignmentResult(target_to_source=[[] for _ in range(max(0, num_target))])
    for i in range(num_target):
        a = i * num_source / num_target
        b = (i + 1) * num_source / num_target
        overlaps: List[Tuple[int, float]] = []
        for j in range(int(a), min(num_source, int(b) + 1)):
            w = min(b, j + 1) - max(a, j)
            if w > 0:
                overlaps.append((j, w))
        ssum = sum(w for _, w in overlaps)
        target_to_source.append([(j, w / ssum) for (j, w) in overlaps] if ssum > 0 else [])
    return AlignmentResult(target_to_source=target_to_source)


def alignment_weight_matrix(alignment: AlignmentResult, num_source: int) -> torch.Tensor:
    """
    Dense (T, S) pooling weights. Target tokens with no overlapping source token
    (e.g. a trailing space the source text stripped) reuse the previous target
    token's weights; the first one falls back to source position 0.
    """
    T = len(alignment.target_to_source)
    W = torch.zeros((T, num_source), dtype=torch.float32)
    if num_source <= 0:
        return W
    for i, src_list in enumerate(alignment.target_to_source):
        for j, w in src_list:
            if 0 <= int(j) < num_source:
                W[i, int(j)] += float(w)
        if W[i].sum() <= 0:
            if i > 0:
                W[i] = W[i - 1]
            else:
                W[i, 0] = 1.0
    return W


def pool_aligned_kv(
    source_k: torch.Tensor,
    source_v: torch.Tensor,
    alignment: AlignmentResult,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Pool source KV along sequence dim to match target length.

    Shapes:
      source_k/source_v: (B, H, S, D)
      returns aligned_k/aligned_v: (B, H, T, D)
    """
    B, H, S, D = source_k.shape
    T = len(alignment.target_to_source)

    if S == 0:
        # No source positions to pool (e.g. teacher text KV length 0).
        return source_k.new_zeros((B, H, T, D)), source_v.new_zeros((B, H, T, D))

    W = alignment_weight_matrix(alignment, S).to(device=source_k.device, dtype=source_k.dtype)
    out_k = torch.einsum("ts,bhsd->bhtd", W, source_k)
    out_v = torch.einsum("ts,bhsd->bhtd", W, source_v)
    return out_k, out_v
