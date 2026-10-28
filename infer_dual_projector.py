from __future__ import annotations

import sys
import argparse
import json
from pathlib import Path
from typing import Dict, Tuple

# Allow running as a script: `python ocr_to_qwen/infer_dual_projector.py ...`
_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoModel

from ocr_to_qwen.models.dual_projector import DeepSeekOCR2ToQwen25DualProjector, _as_past_kv, prefill_qwen_prompt, projector_dtype_from_cfg, visual_projector_kwargs_from_cfg
from ocr_to_qwen.qwen_greedy_from_past import greedy_decode_from_past
from ocr_to_qwen.DeepSeek_OCR_2_shim import build_deepseek_ocr2_inputs


def _patch_transformers_llama_attention_symbols() -> None:
    try:
        import inspect
        from transformers.models.llama import modeling_llama
    except Exception:
        return
    if not hasattr(modeling_llama, "LlamaFlashAttention2") and hasattr(modeling_llama, "LlamaAttention"):
        modeling_llama.LlamaFlashAttention2 = modeling_llama.LlamaAttention  # type: ignore[attr-defined]

    try:
        sig = inspect.signature(modeling_llama.LlamaAttention.forward)  # type: ignore[attr-defined]
        needs_pos_emb = "position_embeddings" in sig.parameters
    except Exception:
        needs_pos_emb = False

    if needs_pos_emb:
        _orig_forward = modeling_llama.LlamaAttention.forward  # type: ignore[attr-defined]

        def _forward_compat(
            self,
            hidden_states,
            attention_mask=None,
            position_ids=None,
            past_key_value=None,
            output_attentions=False,
            use_cache=False,
            cache_position=None,
            position_embeddings=None,
            **kwargs,
        ):
            if position_embeddings is None:
                if hasattr(self, "rotary_emb") and position_ids is not None:
                    try:
                        position_embeddings = self.rotary_emb(hidden_states, position_ids)  # type: ignore[misc]
                    except Exception:
                        position_embeddings = None
            return _orig_forward(
                self,
                hidden_states=hidden_states,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_value=past_key_value,
                output_attentions=output_attentions,
                use_cache=use_cache,
                cache_position=cache_position,
                position_embeddings=position_embeddings,
                **kwargs,
            )

        modeling_llama.LlamaAttention.forward = _forward_compat  # type: ignore[assignment]

def _to_dynamic_cache(past_kv_list):
    from transformers.cache_utils import DynamicCache
    cache = DynamicCache()
    for layer_idx, (k, v) in enumerate(past_kv_list):
        cache.update(k, v, layer_idx)
    return cache


def _load_tokenizer_robust(model_path: str, *, trust_remote_code: bool, prefer_slow: bool = False):
    from transformers import AutoTokenizer, PreTrainedTokenizerFast
    from pathlib import Path
    import json as _json

    try:
        return AutoTokenizer.from_pretrained(
            model_path,
            trust_remote_code=trust_remote_code,
            use_fast=not prefer_slow,
        )
    except ValueError as e:
        msg = str(e)
        if "Tokenizer class" not in msg or "does not exist" not in msg:
            raise

    mp = Path(model_path)
    tok_json = mp / "tokenizer.json"
    if not tok_json.exists():
        return AutoTokenizer.from_pretrained(model_path, trust_remote_code=trust_remote_code, use_fast=False)

    tok = PreTrainedTokenizerFast(tokenizer_file=str(tok_json))
    for fname in ("special_tokens_map.json", "tokenizer_config.json"):
        p = mp / fname
        if not p.exists():
            continue
        try:
            cfg = _json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        for k in ("bos_token", "eos_token", "unk_token", "pad_token"):
            v = cfg.get(k)
            if isinstance(v, str) and getattr(tok, k, None) is None:
                setattr(tok, k, v)
    return tok


def _load_json(path: str) -> Dict[str, object]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _pick_devices(layout: str) -> Tuple[str, str]:
    if layout == "2gpu":
        return "cuda:0", "cuda:1"
    if layout == "1gpu":
        return "cuda:0", "cuda:0"
    return "cuda:0", "cuda:1" if torch.cuda.device_count() >= 2 else "cuda:0"

def _set_cuda_device_from_str(device: str) -> None:
    if not isinstance(device, str):
        return
    if not device.startswith("cuda:"):
        return
    try:
        idx = int(device.split(":")[1])
    except Exception:
        return
    if torch.cuda.is_available():
        try:
            torch.cuda.set_device(idx)
        except Exception:
            pass


@torch.no_grad()
def _freeze(model: torch.nn.Module):
    for p in model.parameters():
        p.requires_grad = False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint_dir", required=True)
    parser.add_argument("--image_file", required=True)
    parser.add_argument("--user_prompt", required=True)
    parser.add_argument("--max_new_tokens", type=int, default=512)
    args = parser.parse_args()

    cfg = _load_json(args.config)
    model_cfg = cfg["model"]
    train_cfg = cfg.get("training", {})

    _patch_transformers_llama_attention_symbols()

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

    qwen = AutoModelForCausalLM.from_pretrained(qwen_path, torch_dtype=torch_dtype, trust_remote_code=True).to(base_device).eval()
    teacher = AutoModel.from_pretrained(teacher_path, torch_dtype=torch_dtype, trust_remote_code=True).to(teacher_device).eval()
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

    ckpt = Path(args.checkpoint_dir) / "dual_projector.pt"
    state = torch.load(ckpt, map_location="cpu")
    projector.load_state_dict(state, strict=True)

    teacher_inputs = build_deepseek_ocr2_inputs(
        teacher_tokenizer=teacher_tok,
        image_file=args.image_file,
        user_prompt=args.user_prompt,
        base_size=int(train_cfg.get("teacher_image_base_size", 1024)),
        image_size=int(train_cfg.get("teacher_image_size", 768)),
        crop_mode=bool(train_cfg.get("teacher_crop_mode", True)),
    )
    # Move image tensors to teacher device
    t_images = []
    for (images_crop, images_ori) in teacher_inputs["images"]:
        t_images.append((images_crop.to(teacher_device), images_ori.to(teacher_device)))

    with torch.no_grad():
        t_out = teacher(
            input_ids=teacher_inputs["input_ids"].to(teacher_device),
            images=t_images,
            images_seq_mask=teacher_inputs["images_seq_mask"].to(teacher_device),
            images_spatial_crop=teacher_inputs["images_spatial_crop"].to(teacher_device),
            use_cache=True,
            return_dict=True,
        )
        teacher_past = _as_past_kv(t_out.past_key_values)

    with torch.no_grad():
        q_prompt_ids_full = qwen_tok(args.user_prompt, return_tensors="pt", add_special_tokens=False)["input_ids"].to(base_device)
        if q_prompt_ids_full.numel() == 0:
            raise ValueError("Qwen tokenized an empty user_prompt; check tokenizer / prompt string.")
        # Kick-start: prompt[:-1] -> past_kv; prompt[-1] -> first input_ids.
        # See note in qwen_greedy_from_past.py for why this matches training.
        if q_prompt_ids_full.shape[1] >= 2:
            q_prefix_ids = q_prompt_ids_full[:, :-1]
            kick_ids = q_prompt_ids_full[:, -1:]
        else:
            space_ids = qwen_tok(" ", return_tensors="pt", add_special_tokens=False)["input_ids"].to(base_device)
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
        raw_user_prompt=args.user_prompt,
        images_seq_mask=teacher_inputs["images_seq_mask"][0].to(teacher_device),
        teacher_text_positions=teacher_inputs["text_positions"],
        teacher_text_segment=teacher_inputs["text_segment"],
        alignment_strategy=str(model_cfg.get("alignment_strategy", "char_span_overlap")),
        fallback_alignment_strategy=str(model_cfg.get("fallback_alignment_strategy", "proportional")),
        visual_prefix=visual_prefix,
    )

    past_on_base = [(k.to(base_device), v.to(base_device)) for (k, v) in final.final_past]
    past_on_base = _to_dynamic_cache(past_on_base)
    text = greedy_decode_from_past(
        qwen,
        qwen_tok,
        past_on_base,
        max_new_tokens=args.max_new_tokens,
        base_device=base_device,
        start_token_ids=kick_ids,
        repetition_penalty=1.2,
        no_repeat_ngram_size=4,
    )
    print(text)


if __name__ == "__main__":
    main()

