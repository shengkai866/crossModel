from __future__ import annotations

import argparse
import dataclasses
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoModel

from ocr_to_qwen.data.vl_dataset import JSONLVLDataset
from ocr_to_qwen.models.dual_projector import (
    DeepSeekOCR2ToQwen25DualProjector,
    _as_past_kv,
    prefill_qwen_prompt,
    projector_dtype_from_cfg,
    visual_projector_kwargs_from_cfg,
)
from ocr_to_qwen.qwen_greedy_from_past import greedy_decode_from_past
from ocr_to_qwen.train_dual_projector import (
    _ce_loss,
    _deepseek_build_inputs_from_image_and_prompt,
    _freeze,
    _load_json,
    _load_tokenizer_robust,
    _patch_transformers_llama_attention_symbols,
    _pick_devices,
    _set_cuda_device_from_str,
    _to_dynamic_cache,
)


def _load_models_and_projector(cfg: Dict, args: argparse.Namespace):
    model_cfg = cfg["model"]
    train_cfg = cfg.get("training", {})

    dtype_name = str(model_cfg.get("dtype", "bf16")).lower()
    if dtype_name in ("bf16", "bfloat16"):
        torch_dtype = torch.bfloat16
    elif dtype_name in ("fp16", "float16"):
        torch_dtype = torch.float16
    else:
        torch_dtype = torch.float32

    base_device, teacher_device = _pick_devices(str(model_cfg.get("device_layout", "2gpu")))
    _set_cuda_device_from_str(teacher_device)

    qwen_path = str(model_cfg["base_model"])
    teacher_path = str(model_cfg["teacher_model"])

    qwen_tok = _load_tokenizer_robust(qwen_path, trust_remote_code=True, prefer_slow=False)
    if qwen_tok.pad_token is None:
        qwen_tok.pad_token = qwen_tok.eos_token
        qwen_tok.pad_token_id = qwen_tok.eos_token_id

    teacher_tok = _load_tokenizer_robust(teacher_path, trust_remote_code=True, prefer_slow=True)
    if teacher_tok.pad_token is None:
        teacher_tok.pad_token = teacher_tok.eos_token
        teacher_tok.pad_token_id = teacher_tok.eos_token_id

    qwen = AutoModelForCausalLM.from_pretrained(
        qwen_path, torch_dtype=torch_dtype, trust_remote_code=True
    ).to(base_device)
    teacher = AutoModel.from_pretrained(
        teacher_path, torch_dtype=torch_dtype, trust_remote_code=True
    ).to(teacher_device)
    qwen.eval()
    teacher.eval()
    _freeze(qwen)
    _freeze(teacher)

    with torch.no_grad():
        dummy_ids = qwen_tok("hi", return_tensors="pt", add_special_tokens=False)["input_ids"].to(base_device)
        out = qwen(input_ids=dummy_ids, use_cache=True, return_dict=True)
        past = _as_past_kv(out.past_key_values)
        num_layers_target = len(past)
        target_num_kv_heads = past[0][0].shape[1]
        target_head_dim = past[0][0].shape[3]

        t_ids = teacher_tok("hi", return_tensors="pt", add_special_tokens=False)["input_ids"].to(teacher_device)
        t_out = teacher(input_ids=t_ids, use_cache=True, return_dict=True)
        t_past = _as_past_kv(t_out.past_key_values)
        num_layers_source = len(t_past)
        source_num_kv_heads = t_past[0][0].shape[1]
        source_head_dim = t_past[0][0].shape[3]

    proj_params = model_cfg["projector"]["params"]
    enable_visual = bool(proj_params.get("visual_projector", {}).get("enabled", True))
    enable_text = bool(proj_params.get("text_projector", {}).get("enabled", True))
    num_visual_prefix_tokens = int(proj_params.get("visual_projector", {}).get("num_visual_prefix_tokens", 128))

    v_cfg = proj_params.get("visual_projector", {}) or {}
    t_cfg = proj_params.get("text_projector", {}) or {}
    visual_hidden_dim = int(v_cfg.get("hidden_dim", proj_params.get("hidden_dim", 1024)))
    text_hidden_dim = int(t_cfg.get("hidden_dim", proj_params.get("hidden_dim", 1024)))
    visual_num_layers = int(v_cfg.get("num_layers", proj_params.get("num_layers", 2)))
    text_num_layers = int(t_cfg.get("num_layers", proj_params.get("num_layers", 2)))

    projector = DeepSeekOCR2ToQwen25DualProjector(
        num_layers_target=num_layers_target,
        num_layers_source=num_layers_source,
        source_num_kv_heads=source_num_kv_heads,
        source_head_dim=source_head_dim,
        target_num_kv_heads=target_num_kv_heads,
        target_head_dim=target_head_dim,
        num_visual_prefix_tokens=num_visual_prefix_tokens,
        enable_visual=enable_visual,
        enable_text=enable_text,
        mapping=str(model_cfg.get("mapping", "last_aligned")),
        visual_hidden_dim=visual_hidden_dim,
        visual_num_layers=visual_num_layers,
        text_hidden_dim=text_hidden_dim,
        text_num_layers=text_num_layers,
        dropout=float(proj_params.get("dropout", 0.1)),
        dtype=projector_dtype_from_cfg(model_cfg),
        **visual_projector_kwargs_from_cfg(v_cfg, qwen.config),
    ).to(teacher_device)

    ckpt = Path(args.checkpoint_dir) / "dual_projector.pt"
    if not ckpt.is_file():
        raise FileNotFoundError(f"Missing projector checkpoint: {ckpt}")
    state = torch.load(ckpt, map_location="cpu")
    projector.load_state_dict(state, strict=True)

    projector.eval()
    _freeze(projector)

    alignment_strategy = str(model_cfg.get("alignment_strategy", "char_span_overlap"))
    fallback_alignment_strategy = str(model_cfg.get("fallback_alignment_strategy", "proportional"))
    teacher_base_size = int(train_cfg.get("teacher_image_base_size", 1024))
    teacher_image_size = int(train_cfg.get("teacher_image_size", 768))
    teacher_crop_mode = bool(train_cfg.get("teacher_crop_mode", True))

    return {
        "qwen": qwen,
        "teacher": teacher,
        "projector": projector,
        "qwen_tok": qwen_tok,
        "teacher_tok": teacher_tok,
        "base_device": base_device,
        "teacher_device": teacher_device,
        "alignment_strategy": alignment_strategy,
        "fallback_alignment_strategy": fallback_alignment_strategy,
        "teacher_base_size": teacher_base_size,
        "teacher_image_size": teacher_image_size,
        "teacher_crop_mode": teacher_crop_mode,
        "prefill_with_visual": bool(model_cfg.get("prefill_with_visual", False)),
    }


def _qwen_prompt_kick_ids(
    qwen_tok,
    user_prompt: str,
    base_device: str,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Return (prefix_ids for prefill, kick_ids for first decode step)."""
    q_prompt_ids_full = qwen_tok(user_prompt, return_tensors="pt", add_special_tokens=False)["input_ids"].to(
        base_device
    )
    if q_prompt_ids_full.numel() == 0:
        raise ValueError("Qwen tokenized an empty user_prompt; check tokenizer / prompt string.")

    if q_prompt_ids_full.shape[1] >= 2:
        return q_prompt_ids_full[:, :-1], q_prompt_ids_full[:, -1:]

    space_ids = qwen_tok(" ", return_tensors="pt", add_special_tokens=False)["input_ids"].to(base_device)
    if space_ids.shape[1] == 0:
        raise ValueError("Cannot build kickstart for a single-token prompt.")
    return space_ids, q_prompt_ids_full[:, -1:]


@torch.no_grad()
def _eval_one_sample(
    bundle: Dict,
    sample,
    *,
    max_new_tokens: int,
    repetition_penalty: float,
    no_repeat_ngram_size: int,
) -> Tuple[float, str]:
    """
    One pass: build final past_kv, compute teacher-forcing CE loss, then greedy-decode prediction.
    """
    qwen = bundle["qwen"]
    teacher = bundle["teacher"]
    projector = bundle["projector"]
    qwen_tok = bundle["qwen_tok"]
    teacher_tok = bundle["teacher_tok"]
    base_device = bundle["base_device"]
    teacher_device = bundle["teacher_device"]

    _set_cuda_device_from_str(teacher_device)
    teacher_inputs = _deepseek_build_inputs_from_image_and_prompt(
        teacher_tokenizer=teacher_tok,
        image_file=sample.image_path,
        user_prompt=sample.user_prompt,
        base_size=bundle["teacher_base_size"],
        image_size=bundle["teacher_image_size"],
        crop_mode=bundle["teacher_crop_mode"],
    )
    t_input_ids = teacher_inputs["input_ids"].to(teacher_device)
    t_images = []
    for (images_crop, images_ori) in teacher_inputs["images"]:
        t_images.append((images_crop.to(teacher_device), images_ori.to(teacher_device)))
    t_images_seq_mask = teacher_inputs["images_seq_mask"].to(teacher_device)
    t_images_spatial_crop = teacher_inputs["images_spatial_crop"].to(teacher_device)

    t_out = teacher(
        input_ids=t_input_ids,
        images=t_images,
        images_seq_mask=t_images_seq_mask,
        images_spatial_crop=t_images_spatial_crop,
        use_cache=True,
        return_dict=True,
    )
    teacher_past = _as_past_kv(t_out.past_key_values)

    q_prompt_ids, q_kick_id = _qwen_prompt_kick_ids(qwen_tok, sample.user_prompt, base_device)
    qwen_prompt_past, visual_prefix = prefill_qwen_prompt(
        projector,
        qwen,
        q_prompt_ids,
        teacher_past=teacher_past,
        images_seq_mask=t_images_seq_mask[0],
        prefill_with_visual=bundle["prefill_with_visual"],
    )

    final = projector.build_final_past(
        teacher_past=teacher_past,
        qwen_prompt_past=qwen_prompt_past,
        qwen_tokenizer=qwen_tok,
        teacher_tokenizer=teacher_tok,
        raw_user_prompt=sample.user_prompt,
        images_seq_mask=t_images_seq_mask[0],
        teacher_text_positions=teacher_inputs["text_positions"],
        teacher_text_segment=teacher_inputs["text_segment"],
        alignment_strategy=bundle["alignment_strategy"],
        fallback_alignment_strategy=bundle["fallback_alignment_strategy"],
        visual_prefix=visual_prefix,
    )

    past_list =[(k.to(base_device), v.to(base_device)) for (k, v) in final.final_past]
    # Qwen2 attention appends to a passed Cache even with use_cache=False, so the
    # teacher-forcing pass and greedy decode must each get their own DynamicCache.
    # Otherwise decode starts from [ctx; kick; target_response; eos] (answer leak + OOD).
    tf_past = _to_dynamic_cache(past_list)
    past_on_base = _to_dynamic_cache(past_list)

    # --- teacher-forcing loss on target_response ---
    resp_ids = qwen_tok(sample.target_response, return_tensors="pt", add_special_tokens=False)["input_ids"].to(
        base_device
    )
    # Same as training: response is supervised with a trailing EOS.
    if qwen_tok.eos_token_id is not None:
        eos = torch.tensor([[qwen_tok.eos_token_id]], dtype=resp_ids.dtype, device=base_device)
        resp_ids = torch.cat([resp_ids, eos], dim=1)
    if q_kick_id is not None:
        kick_on_base = q_kick_id.to(base_device)
        input_ids = torch.cat([kick_on_base, resp_ids], dim=1)
        ignore_prefix = torch.full(
            (resp_ids.shape[0], 1), fill_value=-100, dtype=resp_ids.dtype, device=base_device
        )
        labels = torch.cat([ignore_prefix, resp_ids], dim=1)
    else:
        labels = resp_ids.clone()
        input_ids = resp_ids.clone()
    past_len = tf_past.get_seq_length()
    cur_len = input_ids.shape[1]
    attn_mask = torch.ones((1, past_len + cur_len), device=base_device, dtype=torch.long)

    out = qwen(
        input_ids=input_ids,
        attention_mask=attn_mask,
        past_key_values=tf_past,
        use_cache=False,
        return_dict=True,
    )
    loss = float(_ce_loss(out.logits, labels, ignore_index=-100).detach().cpu().item())

    # --- greedy generation (same past_kv + kick-start as inference) ---
    kick_for_decode = q_kick_id.to(base_device) if q_kick_id is not None else None
    prediction = greedy_decode_from_past(
        qwen,
        qwen_tok,
        past_on_base,
        max_new_tokens=max_new_tokens,
        base_device=base_device,
        start_token_ids=kick_for_decode,
        repetition_penalty=repetition_penalty,
        no_repeat_ngram_size=no_repeat_ngram_size,
    )

    return loss, prediction


def _preview(text: str, n: int = 80) -> str:
    return (text[:n] + "…") if len(text) > n else text


def _loss_for_json(loss_v: float) -> Optional[float]:
    """JSON does not support NaN/Inf; use null for non-finite values."""
    return float(loss_v) if math.isfinite(loss_v) else None


def _format_loss(loss_v: float) -> str:
    return f"{loss_v:.6f}" if math.isfinite(loss_v) else "nan"


def main() -> None:
    ap = argparse.ArgumentParser(
        description=(
            "Eval DeepSeek-OCR2 → Qwen2.5 dual projector: teacher-forcing CE loss "
            "+ greedy prediction on JSONL."
        )
    )
    ap.add_argument("--config", required=True, help="Same JSON as train_dual_projector.py")
    ap.add_argument("--checkpoint_dir", required=True, help="Directory containing dual_projector.pt")
    ap.add_argument("--eval_jsonl", required=True, help="JSONL with image_path, user_prompt, target_response")
    ap.add_argument("--limit", type=int, default=None, help="Evaluate only first N samples (default: all)")
    ap.add_argument("--print_every", type=int, default=1, help="Print per-sample line every N steps (default: 1)")
    ap.add_argument("--out_jsonl", default=None, help="Write per-sample JSONL (loss + prediction + target)")
    ap.add_argument("--max_new_tokens", type=int, default=None, help="Max tokens to generate (default: from config training.max_new_tokens or 128)")
    ap.add_argument("--repetition_penalty", type=float, default=1.2, help="Greedy decode repetition penalty (1.0 = off)")
    ap.add_argument("--no_repeat_ngram_size", type=int, default=4, help="Block repeating n-grams (0 = off)")
    ap.add_argument(
        "--ablation",
        default="none",
        choices=["none", "swap_image", "no_visual", "no_text", "prompt_only"],
        help=(
            "Diagnostics for whether the projector actually uses the image: "
            "swap_image = teacher sees ANOTHER sample's image (prompt/target unchanged); "
            "no_visual = drop the visual prefix; no_text = skip text KV fusion; "
            "prompt_only = plain Qwen on the prompt (no projector at all)."
        ),
    )
    args = ap.parse_args()

    _patch_transformers_llama_attention_symbols()
    cfg = _load_json(args.config)
    train_cfg = cfg.get("training", {})

    max_new_tokens = args.max_new_tokens
    if max_new_tokens is None:
        max_new_tokens = int(train_cfg.get("max_new_tokens", 128))

    bundle = _load_models_and_projector(cfg, args)
    # Disabling a branch at eval time is clean: with no visual prefix, P=0 and the prompt is
    # prefilled at 0..L-1, so all query<->key relative distances stay consistent.
    projector = bundle["projector"]
    if args.ablation in ("no_visual", "prompt_only"):
        projector.enable_visual = False
    if args.ablation in ("no_text", "prompt_only"):
        projector.enable_text = False

    ds = JSONLVLDataset(args.eval_jsonl)
    n_total = len(ds)
    n = n_total if args.limit is None else min(int(args.limit), n_total)

    print(
        f"[eval] dataset={args.eval_jsonl} n_samples={n} / {n_total} "
        f"checkpoint={args.checkpoint_dir} max_new_tokens={max_new_tokens} ablation={args.ablation} "
        f"(visual={projector.enable_visual}, text={projector.enable_text})",
        flush=True,
    )

    out_f = None
    if args.out_jsonl:
        Path(args.out_jsonl).parent.mkdir(parents=True, exist_ok=True)
        out_f = open(args.out_jsonl, "w", encoding="utf-8")

    losses: List[float] = []
    error_count = 0
    try:
        for i in tqdm(range(n), desc="eval", ncols=100):
            sample = ds[i]
            loss_v = float("nan")
            prediction = ""
            error_msg: Optional[str] = None

            run_sample = sample
            if args.ablation == "swap_image":
                # Deterministic partner half the file away; step forward until the image differs.
                j = (i + n_total // 2) % n_total
                while ds[j].image_path == sample.image_path:
                    j = (j + 1) % n_total
                run_sample = dataclasses.replace(sample, image_path=ds[j].image_path)

            try:
                loss_v, prediction = _eval_one_sample(
                    bundle,
                    run_sample,
                    max_new_tokens=max_new_tokens,
                    repetition_penalty=args.repetition_penalty,
                    no_repeat_ngram_size=args.no_repeat_ngram_size,
                )
            except Exception as exc:
                error_msg = f"{type(exc).__name__}: {exc}"
                prediction = f"<error: {error_msg}>"
                error_count += 1
                if error_count <= 3:
                    print(f"[eval] sample {i} failed: {error_msg}", flush=True)

            if math.isfinite(loss_v):
                losses.append(loss_v)

            row: Dict[str, Any] = {
                "idx": i,
                "id": sample.sample_id,
                "loss": _loss_for_json(loss_v),
                "image_path": sample.image_path,
                "user_prompt": sample.user_prompt,
                "target_response": sample.target_response,
                "prediction": prediction,
            }
            if run_sample is not sample:
                row["teacher_image_path"] = run_sample.image_path
            if error_msg is not None:
                row["error"] = error_msg
            if out_f:
                out_f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                out_f.flush()

            if args.print_every > 0 and (i % args.print_every == 0):
                sid = sample.sample_id or ""
                print(
                    f"[eval] i={i} id={sid} ablation={args.ablation} loss={_format_loss(loss_v)}\n"
                    f"  target={_preview(sample.target_response)!r}\n"
                    f"  pred={_preview(prediction, 120)!r}",
                    flush=True,
                )
    finally:
        if out_f:
            out_f.close()

    finite = losses
    failed_n = n - len(finite)
    mean_loss = sum(finite) / len(finite) if finite else float("nan")
    print(
        f"[eval] mean_loss={_format_loss(mean_loss)} over_n={n} finite_n={len(finite)} "
        f"failed_n={failed_n} error_count={error_count}",
        flush=True,
    )


if __name__ == "__main__":
    main()
