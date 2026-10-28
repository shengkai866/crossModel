from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, Tuple

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import torch
from tqdm import tqdm
from transformers import AutoModel, AutoModelForCausalLM

from ocr_to_qwen.data.vl_dataset import JSONLVLDataset
from ocr_to_qwen.DeepSeek_OCR_2_shim import build_deepseek_ocr2_inputs
from ocr_to_qwen.infer_dual_projector import (
    _freeze,
    _load_json,
    _load_tokenizer_robust,
    _patch_transformers_llama_attention_symbols,
    _pick_devices,
    _set_cuda_device_from_str,
    _to_dynamic_cache,
)
from ocr_to_qwen.models.dual_projector import DeepSeekOCR2ToQwen25DualProjector, _as_past_kv, prefill_qwen_prompt, projector_dtype_from_cfg, visual_projector_kwargs_from_cfg
from ocr_to_qwen.qwen_greedy_from_past import greedy_decode_from_past


def _load_stack(cfg: Dict[str, Any], checkpoint_dir: str) -> Dict[str, Any]:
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
    ).to(base_device).eval()
    teacher = AutoModel.from_pretrained(
        teacher_path, torch_dtype=torch_dtype, trust_remote_code=True
    ).to(teacher_device).eval()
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
    ).to(teacher_device).eval()

    ckpt = Path(checkpoint_dir) / "dual_projector.pt"
    if not ckpt.is_file():
        raise FileNotFoundError(f"Missing projector checkpoint: {ckpt}")
    state = torch.load(ckpt, map_location="cpu")
    projector.load_state_dict(state, strict=True)
    _freeze(projector)

    return {
        "cfg": cfg,
        "model_cfg": model_cfg,
        "train_cfg": train_cfg,
        "qwen": qwen,
        "teacher": teacher,
        "projector": projector,
        "qwen_tok": qwen_tok,
        "teacher_tok": teacher_tok,
        "base_device": base_device,
        "teacher_device": teacher_device,
        "torch_dtype": torch_dtype,
    }


@torch.no_grad()
def _generate_one(
    stack: Dict[str, Any],
    sample,
    *,
    max_new_tokens: int,
    repetition_penalty: float = 1.2,
    no_repeat_ngram_size: int = 4,
) -> str:
    qwen = stack["qwen"]
    teacher = stack["teacher"]
    projector = stack["projector"]
    qwen_tok = stack["qwen_tok"]
    teacher_tok = stack["teacher_tok"]
    base_device = stack["base_device"]
    teacher_device = stack["teacher_device"]
    model_cfg = stack["model_cfg"]
    train_cfg = stack["train_cfg"]

    _set_cuda_device_from_str(teacher_device)
    teacher_inputs = build_deepseek_ocr2_inputs(
        teacher_tokenizer=teacher_tok,
        image_file=sample.image_path,
        user_prompt=sample.user_prompt,
        base_size=int(train_cfg.get("teacher_image_base_size", 1024)),
        image_size=int(train_cfg.get("teacher_image_size", 768)),
        crop_mode=bool(train_cfg.get("teacher_crop_mode", True)),
    )
    t_images = []
    for (images_crop, images_ori) in teacher_inputs["images"]:
        t_images.append((images_crop.to(teacher_device), images_ori.to(teacher_device)))

    t_out = teacher(
        input_ids=teacher_inputs["input_ids"].to(teacher_device),
        images=t_images,
        images_seq_mask=teacher_inputs["images_seq_mask"].to(teacher_device),
        images_spatial_crop=teacher_inputs["images_spatial_crop"].to(teacher_device),
        use_cache=True,
        return_dict=True,
    )
    teacher_past = _as_past_kv(t_out.past_key_values)

    # ------------------------------------------------------------------
    # Kick-start fix for training/inference mismatch:
    # Training only supervises shift positions inside resp_ids (resp[0] is
    # never directly predicted). So at inference time we must feed the
    # *last prompt token* as the first input_ids, and let past_kv hold the
    # prompt[:-1] KV. Then logits at that step predict "next-token-after-prompt",
    # which is exactly what later steps were trained to produce.
    # ------------------------------------------------------------------
    q_prompt_ids_full = qwen_tok(
        sample.user_prompt, return_tensors="pt", add_special_tokens=False
    )["input_ids"].to(base_device)
    if q_prompt_ids_full.numel() == 0:
        raise ValueError("Qwen tokenized an empty user_prompt; check tokenizer / prompt string.")

    if q_prompt_ids_full.shape[1] >= 2:
        q_prefix_ids = q_prompt_ids_full[:, :-1]
        kick_ids = q_prompt_ids_full[:, -1:]
    else:
        # Degenerate: prompt is a single token. Use it as both kickstart and
        # avoid empty prefix by feeding a dummy single space first.
        space_ids = qwen_tok(" ", return_tensors="pt", add_special_tokens=False)["input_ids"].to(base_device)
        if space_ids.shape[1] == 0:
            raise ValueError("Cannot build kickstart for a single-token prompt without a non-empty tokenization of ' '.")
        q_prefix_ids = space_ids
        kick_ids = q_prompt_ids_full[:, -1:]

    qwen_prompt_past, visual_prefix = prefill_qwen_prompt(
        projector,
        qwen,
        q_prefix_ids,
        teacher_past=teacher_past,
        images_seq_mask=teacher_inputs["images_seq_mask"][0].to(teacher_device),
        prefill_with_visual=bool(model_cfg.get("prefill_with_visual", False)),
    )

    final = projector.build_final_past(
        teacher_past=teacher_past,
        qwen_prompt_past=qwen_prompt_past,
        qwen_tokenizer=qwen_tok,
        teacher_tokenizer=teacher_tok,
        raw_user_prompt=sample.user_prompt,
        images_seq_mask=teacher_inputs["images_seq_mask"][0].to(teacher_device),
        teacher_text_positions=teacher_inputs["text_positions"],
        teacher_text_segment=teacher_inputs["text_segment"],
        alignment_strategy=str(model_cfg.get("alignment_strategy", "char_span_overlap")),
        fallback_alignment_strategy=str(model_cfg.get("fallback_alignment_strategy", "proportional")),
        visual_prefix=visual_prefix,
    )

    past_on_base = [(k.to(base_device), v.to(base_device)) for (k, v) in final.final_past]
    past_on_base = _to_dynamic_cache(past_on_base)
    return greedy_decode_from_past(
        qwen,
        qwen_tok,
        past_on_base,
        max_new_tokens=max_new_tokens,
        base_device=base_device,
        start_token_ids=kick_ids,
        repetition_penalty=repetition_penalty,
        no_repeat_ngram_size=no_repeat_ngram_size,
    )


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Batch-generate answers: DeepSeek-OCR2 + dual projector + Qwen2.5 (same path as infer_dual_projector.py)."
    )
    ap.add_argument("--config", required=True)
    ap.add_argument("--checkpoint_dir", required=True)
    ap.add_argument("--input_jsonl", required=True, help="JSONL with image_path, user_prompt, target_response")
    ap.add_argument("--out_jsonl", required=True, help="Write one JSON per line: id, user_prompt, target_response, prediction")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--max_new_tokens", type=int, default=512)
    ap.add_argument("--print_every", type=int, default=1, help="Print a short line every N samples (0 = tqdm only)")
    ap.add_argument("--repetition_penalty", type=float, default=1.2,
                    help="HF-style repetition penalty applied to recently emitted tokens (1.0 = off).")
    ap.add_argument("--no_repeat_ngram_size", type=int, default=4,
                    help="Block repeating n-grams during greedy decode (0 = off).")
    args = ap.parse_args()

    _patch_transformers_llama_attention_symbols()
    cfg = _load_json(args.config)
    stack = _load_stack(cfg, args.checkpoint_dir)

    ds = JSONLVLDataset(args.input_jsonl)
    n_total = len(ds)
    n = n_total if args.limit is None else min(int(args.limit), n_total)

    Path(args.out_jsonl).parent.mkdir(parents=True, exist_ok=True)
    print(
        f"[gen] input={args.input_jsonl} n={n}/{n_total} checkpoint={args.checkpoint_dir} -> {args.out_jsonl}",
        flush=True,
    )

    with open(args.out_jsonl, "w", encoding="utf-8") as out_f:
        for i in tqdm(range(n), desc="generate", ncols=100):
            sample = ds[i]
            try:
                pred = _generate_one(
                    stack,
                    sample,
                    max_new_tokens=args.max_new_tokens,
                    repetition_penalty=args.repetition_penalty,
                    no_repeat_ngram_size=args.no_repeat_ngram_size,
                )
            except Exception as e:
                pred = f"<error: {e!r}>"

            row = {
                "idx": i,
                "id": sample.sample_id,
                "image_path": sample.image_path,
                "user_prompt": sample.user_prompt,
                "target_response": sample.target_response,
                "prediction": pred,
            }
            out_f.write(json.dumps(row, ensure_ascii=False) + "\n")
            out_f.flush()

            if args.print_every > 0 and (i % args.print_every == 0):
                sid = sample.sample_id or ""
                prev = pred[:200] + ("…" if len(pred) > 200 else "")
                print(f"[gen] i={i} id={sid} pred_preview={prev!r}", flush=True)

    print(f"[gen] done wrote {n} lines to {args.out_jsonl}", flush=True)


if __name__ == "__main__":
    main()
