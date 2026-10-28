"""
Greedy decode from an existing past_key_values (e.g. after projector injection).

Why a custom loop:
- Some transformers + DynamicCache + `model.generate()` combos hit
  `IndexError: index -1 is out of bounds for dimension 0 with size 0` inside
  prepare_inputs (cache_position). A plain forward loop avoids that path.

Why the kickstart matters:
- The dual-projector training only supervises shift positions inside `resp_ids`
  (logits[:, :-1] vs labels[:, 1:]). It never supervises predicting `resp[0]`
  from the past_kv alone. So starting from a generic BOS/EOS token is OOD.
- The cleanest fix at inference time: feed the *last prompt token* as the first
  `input_ids`, and put `prompt[:-1]` into past_kv. Then logits at that position
  predict "next token after the full prompt", i.e. exactly `resp[0]`, and every
  later step matches what training supervised.
"""

from __future__ import annotations

from typing import Any, Optional, Sequence

import torch


@torch.no_grad()
def greedy_decode_from_past(
    qwen: Any,
    qwen_tok: Any,
    past_key_values: Any,
    *,
    max_new_tokens: int,
    base_device: str,
    start_token_ids: Optional[torch.Tensor] = None,
    repetition_penalty: float = 1.0,
    repetition_window: int = 64,
    no_repeat_ngram_size: int = 0,
) -> str:
    """
    Args:
        past_key_values: DynamicCache containing all context BEFORE the kickstart
            token (visual prefix + prompt[:-1]).
        start_token_ids: (1, L) long tensor. The first forward will use this as
            `input_ids` (typically L=1, the last prompt token). If None, falls
            back to bos/eos (legacy behaviour; usually OOD for this training).
        repetition_penalty: >1.0 down-weights tokens already generated in the
            last `repetition_window` steps (helps avoid OOD-loop degeneration).
        no_repeat_ngram_size: if >0, block n-gram repeats.
    """
    eos = qwen_tok.eos_token_id

    past_len = int(past_key_values.get_seq_length())
    if past_len <= 0:
        raise RuntimeError(
            f"past_key_values has zero sequence length (get_seq_length={past_len}); "
            "check projector output / Qwen prompt tokenization."
        )

    if start_token_ids is None:
        # legacy fallback: BOS or EOS (almost always wrong for this training)
        sid = qwen_tok.bos_token_id
        if sid is None:
            sid = qwen_tok.eos_token_id
        cur = torch.tensor([[int(sid)]], device=base_device, dtype=torch.long)
    else:
        cur = start_token_ids.to(device=base_device, dtype=torch.long)
        if cur.dim() == 1:
            cur = cur.unsqueeze(0)
        if cur.shape[1] == 0:
            raise ValueError("start_token_ids has zero length")

    attn = torch.ones((1, past_len + cur.shape[1]), device=base_device, dtype=torch.long)
    past_kv = past_key_values
    out_ids: list[int] = []

    def _apply_repetition_penalty(logits_1d: torch.Tensor) -> torch.Tensor:
        if repetition_penalty == 1.0 or not out_ids:
            return logits_1d
        window = out_ids[-repetition_window:] if repetition_window > 0 else out_ids
        if not window:
            return logits_1d
        idx = torch.tensor(list(set(window)), device=logits_1d.device, dtype=torch.long)
        vals = logits_1d.index_select(0, idx)
        # Standard HF-style penalty: positive logits divided, negative logits multiplied.
        new_vals = torch.where(vals > 0, vals / repetition_penalty, vals * repetition_penalty)
        logits_1d = logits_1d.index_copy(0, idx, new_vals)
        return logits_1d

    def _blocked_ngram_ids() -> Optional[Sequence[int]]:
        if no_repeat_ngram_size <= 0 or len(out_ids) < no_repeat_ngram_size:
            return None
        n = no_repeat_ngram_size
        prefix = tuple(out_ids[-(n - 1):]) if n > 1 else ()
        # Find any past start where the n-1 prefix matched, and block the token that followed.
        blocked: list[int] = []
        for i in range(len(out_ids) - n + 1):
            if n == 1:
                blocked.append(out_ids[i])
            else:
                if tuple(out_ids[i : i + n - 1]) == prefix:
                    blocked.append(out_ids[i + n - 1])
        return blocked or None

    for step in range(int(max_new_tokens)):
        out = qwen(
            input_ids=cur,
            attention_mask=attn,
            past_key_values=past_kv,
            use_cache=True,
            return_dict=True,
        )
        logits = out.logits[:, -1, :].squeeze(0)  # (V,)
        logits = _apply_repetition_penalty(logits)
        blocked = _blocked_ngram_ids()
        if blocked:
            logits = logits.clone()
            for b in blocked:
                logits[int(b)] = float("-inf")
        nxt = int(logits.argmax(dim=-1).item())
        if eos is not None and nxt == int(eos):
            break
        out_ids.append(nxt)
        past_kv = out.past_key_values
        cur = torch.tensor([[nxt]], device=base_device, dtype=torch.long)
        pl = int(past_kv.get_seq_length())
        attn = torch.ones((1, pl + 1), device=base_device, dtype=torch.long)

    return qwen_tok.decode(out_ids, skip_special_tokens=True)
