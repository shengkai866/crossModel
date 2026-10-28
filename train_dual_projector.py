from __future__ import annotations

import sys
import argparse
import json
import math
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# Allow running as a script: `python ocr_to_qwen/train_dual_projector.py ...`
# by ensuring the project root (parent of this folder) is on sys.path.
_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import torch
import torch.nn.functional as F
from torch.optim import AdamW
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoModel

from ocr_to_qwen.data.vl_dataset import JSONLVLDataset, HFDocVQADataset
from ocr_to_qwen.models.dual_projector import (
    DeepSeekOCR2ToQwen25DualProjector,
    _as_past_kv,
    projector_dtype_from_cfg,
    visual_projector_kwargs_from_cfg,
    prefill_qwen_prompt,
)

def _to_dynamic_cache(past_kv_list):
    """
    Convert a python list[(k,v)] into transformers DynamicCache so that modern
    models (e.g. Qwen2) can call `past_key_values.get_seq_length()`.
    """
    from transformers.cache_utils import DynamicCache

    cache = DynamicCache()
    for layer_idx, (k, v) in enumerate(past_kv_list):
        cache.update(k, v, layer_idx)
    return cache

def _load_tokenizer_robust(model_path: str, *, trust_remote_code: bool, prefer_slow: bool = False):
    """
    Robust tokenizer loader for environments where `transformers` may not include
    the custom tokenizer class referenced by the model (e.g. Qwen2Tokenizer).

    Strategy:
      1) Try AutoTokenizer.from_pretrained()
      2) If it fails with "Tokenizer class ... does not exist", fall back to
         PreTrainedTokenizerFast(tokenizer_file=tokenizer.json) and load special tokens.
    """
    from transformers import AutoTokenizer, PreTrainedTokenizerFast

    # 1) normal path
    try:
        tok = AutoTokenizer.from_pretrained(
            model_path,
            trust_remote_code=trust_remote_code,
            use_fast=not prefer_slow,
        )
        return tok
    except ValueError as e:
        msg = str(e)
        if "Tokenizer class" not in msg or "does not exist" not in msg:
            raise

    # 2) fallback: tokenizer.json
    mp = Path(model_path)
    tok_json = mp / "tokenizer.json"
    if not tok_json.exists():
        # last resort: retry slow tokenizer
        return AutoTokenizer.from_pretrained(model_path, trust_remote_code=trust_remote_code, use_fast=False)

    tok = PreTrainedTokenizerFast(tokenizer_file=str(tok_json))

    # Load special tokens if present
    for fname in ("special_tokens_map.json", "tokenizer_config.json"):
        p = mp / fname
        if not p.exists():
            continue
        try:
            cfg = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        # special_tokens_map.json style
        for k in ("bos_token", "eos_token", "unk_token", "pad_token"):
            v = cfg.get(k)
            if isinstance(v, str) and getattr(tok, k, None) is None:
                setattr(tok, k, v)
        # tokenizer_config.json may store e.g. {"pad_token": "<|endoftext|>"}
    return tok


def _patch_transformers_llama_attention_symbols() -> None:
    """
    DeepSeek-OCR2's modeling code expects `LlamaFlashAttention2` symbol in
    `transformers.models.llama.modeling_llama`, but some transformers versions
    removed/renamed it. Patch an alias to keep imports working.
    """
    try:
        import inspect
        from transformers.models.llama import modeling_llama
    except Exception:
        return

    # 1) Ensure the imported symbol exists (for DeepSeek-OCR2 import time)
    if not hasattr(modeling_llama, "LlamaFlashAttention2") and hasattr(modeling_llama, "LlamaAttention"):
        modeling_llama.LlamaFlashAttention2 = modeling_llama.LlamaAttention  # type: ignore[attr-defined]

    # 2) Backward-compat shim: newer transformers require `position_embeddings` in forward().
    # DeepSeek-OCR2 code calls with (hidden_states, attention_mask, position_ids, past_key_value, ...).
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
                # Compute rotary position embeddings using the module's rotary_emb if present.
                # This matches newer HF LlamaAttention API.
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


def _set_seed(seed: int):
    import random
    import numpy as np

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _load_json(path: str) -> Dict[str, object]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _pick_devices(layout: str) -> Tuple[str, str]:
    """
    Returns (base_device, teacher_device).
    """
    if layout == "2gpu":
        return "cuda:0", "cuda:1"
    if layout == "1gpu":
        return "cuda:0", "cuda:0"
    # default
    return "cuda:0", "cuda:1" if torch.cuda.device_count() >= 2 else "cuda:0"

def _set_cuda_device_from_str(device: str) -> None:
    """
    Some third-party remote-code calls `.cuda()` without an explicit device, which
    defaults to the current CUDA device (often cuda:0). Ensure the current device
    matches `teacher_device` before invoking such code.
    """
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


def _ensure_dir(p: str):
    Path(p).mkdir(parents=True, exist_ok=True)


def _save_projector(projector: torch.nn.Module, out_dir: str, step: int):
    ckpt = Path(out_dir) / f"checkpoint-{step}"
    ckpt.mkdir(parents=True, exist_ok=True)
    torch.save(projector.state_dict(), ckpt / "dual_projector.pt")


def _save_final(projector: torch.nn.Module, out_dir: str):
    final = Path(out_dir) / "final"
    final.mkdir(parents=True, exist_ok=True)
    torch.save(projector.state_dict(), final / "dual_projector.pt")

def _resolve_output_dir(args: argparse.Namespace, cfg: Dict[str, object]) -> str:
    """
    Priority:
      1) CLI --output_dir (if provided)
      2) cfg["output"]["output_dir"]
      3) cfg["training"]["output_dir"]
    """
    if getattr(args, "output_dir", None):
        return str(args.output_dir)
    out_cfg = cfg.get("output") if isinstance(cfg.get("output"), dict) else {}
    if isinstance(out_cfg, dict) and out_cfg.get("output_dir"):
        return str(out_cfg["output_dir"])
    train_cfg = cfg.get("training") if isinstance(cfg.get("training"), dict) else {}
    if isinstance(train_cfg, dict) and train_cfg.get("output_dir"):
        return str(train_cfg["output_dir"])
    raise ValueError("output_dir not set. Provide --output_dir or set output.output_dir in the config.")

def _resolve_hf_cache_dirs(args: argparse.Namespace, cfg: Dict[str, object], output_dir: str) -> Tuple[Optional[str], str]:
    """
    Returns (hf_cache_dir, hf_image_cache_dir).

    Priority:
      CLI args -> cfg["data"] -> defaults
    """
    data_cfg = cfg.get("data") if isinstance(cfg.get("data"), dict) else {}
    if not isinstance(data_cfg, dict):
        data_cfg = {}

    hf_cache_dir = getattr(args, "hf_cache_dir", None) or data_cfg.get("hf_cache_dir")
    hf_image_cache_dir = (
        getattr(args, "hf_image_cache_dir", None)
        or data_cfg.get("hf_image_cache_dir")
        or str(Path(output_dir) / "hf_images_cache")
    )
    return (str(hf_cache_dir) if hf_cache_dir else None, str(hf_image_cache_dir))


def _deepseek_build_inputs_from_image_and_prompt(
    teacher_tokenizer,
    image_file: str,
    user_prompt: str,
    *,
    base_size: int = 1024,
    image_size: int = 768,
    crop_mode: bool = True,
):
    """
    根据 DeepSeek-OCR2 `infer()` 中的等价逻辑，构造：
      - input_ids (1, S)
      - images: [(images_crop, images_ori)]
      - images_seq_mask (1, S) bool
      - images_spatial_crop (N, 2) long
    """
    # Import helper funcs from local DeepSeek-OCR-2 implementation
    from ocr_to_qwen.DeepSeek_OCR_2_shim import build_deepseek_ocr2_inputs  # noqa: F401

    return build_deepseek_ocr2_inputs(
        teacher_tokenizer=teacher_tokenizer,
        image_file=image_file,
        user_prompt=user_prompt,
        base_size=base_size,
        image_size=image_size,
        crop_mode=crop_mode,
    )


def _ce_loss(logits: torch.Tensor, labels: torch.Tensor, ignore_index: int = -100) -> torch.Tensor:
    # logits: (B,T,V), labels: (B,T)
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = labels[:, 1:].contiguous()
    return F.cross_entropy(
        shift_logits.view(-1, shift_logits.size(-1)),
        shift_labels.view(-1),
        ignore_index=ignore_index,
        reduction="mean",
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--train_jsonl", default=None, help="JSONL file with image_path/user_prompt/target_response")

    # HF direct loading (DocVQA-like). Use when --train_jsonl is not provided.
    parser.add_argument("--hf_repo_id", default=None, help="HF dataset repo id, e.g. lmms-lab/DocVQA")
    parser.add_argument("--hf_name", default="DocVQA", help="HF dataset config/subset name (default: DocVQA)")
    parser.add_argument("--hf_split", default="auto", help="HF split (train/validation/test/auto)")
    parser.add_argument("--hf_cache_dir", default=None, help="HF datasets cache_dir (optional)")
    parser.add_argument("--hf_image_cache_dir", default=None, help="Where to save HF images as files (optional)")
    parser.add_argument("--hf_num_samples", type=int, default=None, help="Limit HF samples (optional)")
    parser.add_argument(
        "--hf_prompt_template",
        default="Question: {question}\nAnswer: ",
        help="Prompt template; must include {question}",
    )
    parser.add_argument("--output_dir", default=None, help="Override output dir (otherwise read from config)")
    parser.add_argument("--num_epochs", type=int, default=None, help="Override training.num_epochs")
    parser.add_argument("--save_steps", type=int, default=None, help="Override training.save_steps")
    parser.add_argument("--learning_rate", type=float, default=None, help="Override training.learning_rate (peak LR)")
    parser.add_argument("--no_shuffle", action="store_true", help="Iterate the dataset in file order (default: reshuffle every epoch)")
    parser.add_argument(
        "--init_checkpoint",
        default=None,
        help="dual_projector.pt to initialise the projector from (e.g. stage-1 OCR pretraining); optimizer/scheduler start fresh",
    )
    args = parser.parse_args()

    cfg = _load_json(args.config)
    model_cfg = cfg["model"]
    train_cfg = cfg["training"]

    # Patch transformers symbols before loading DeepSeek-OCR2 remote code.
    _patch_transformers_llama_attention_symbols()

    _set_seed(int(train_cfg.get("seed", 42)))
    output_dir = _resolve_output_dir(args, cfg)
    _ensure_dir(output_dir)

    dtype_name = str(model_cfg.get("dtype", "bf16")).lower()
    if dtype_name in ("bf16", "bfloat16"):
        torch_dtype = torch.bfloat16
    elif dtype_name in ("fp16", "float16"):
        torch_dtype = torch.float16
    else:
        torch_dtype = torch.float32

    base_device, teacher_device = _pick_devices(str(model_cfg.get("device_layout", "2gpu")))
    _set_cuda_device_from_str(teacher_device)

    # -------------------------
    # Load tokenizers & models
    # -------------------------
    qwen_path = str(model_cfg["base_model"])
    teacher_path = str(model_cfg["teacher_model"])

    # Qwen2/Qwen2.5 tokenizer class may not exist on older transformers.
    qwen_tok = _load_tokenizer_robust(qwen_path, trust_remote_code=True, prefer_slow=False)
    if qwen_tok.pad_token is None:
        qwen_tok.pad_token = qwen_tok.eos_token
        qwen_tok.pad_token_id = qwen_tok.eos_token_id

    # DeepSeek-OCR2 tokenizer files sometimes fail with fast tokenizer parsing on certain
    # tokenizers/tokenizers versions. Prefer slow tokenizer for robustness.
    try:
        teacher_tok = _load_tokenizer_robust(teacher_path, trust_remote_code=True, prefer_slow=True)
    except Exception:
        teacher_tok = _load_tokenizer_robust(teacher_path, trust_remote_code=True, prefer_slow=True)
    if teacher_tok.pad_token is None:
        teacher_tok.pad_token = teacher_tok.eos_token
        teacher_tok.pad_token_id = teacher_tok.eos_token_id

    qwen = AutoModelForCausalLM.from_pretrained(qwen_path, torch_dtype=torch_dtype, trust_remote_code=True).to(base_device)
    teacher = AutoModel.from_pretrained(teacher_path, torch_dtype=torch_dtype, trust_remote_code=True).to(teacher_device)

    qwen.eval()
    teacher.eval()
    _freeze(qwen)
    _freeze(teacher)

    # -------------------------
    # Infer KV dims
    # -------------------------
    # Qwen prompt prefill (dummy) for shape discovery
    with torch.no_grad():
        dummy_ids = qwen_tok("hi", return_tensors="pt", add_special_tokens=False)["input_ids"].to(base_device)
        out = qwen(input_ids=dummy_ids, use_cache=True, return_dict=True)
        past = _as_past_kv(out.past_key_values)
        num_layers_target = len(past)
        target_num_kv_heads = past[0][0].shape[1]
        target_head_dim = past[0][0].shape[3]

    # Teacher text-only dummy (no image) for layer/head dims
    with torch.no_grad():
        t_ids = teacher_tok("hi", return_tensors="pt", add_special_tokens=False)["input_ids"].to(teacher_device)
        try:
            t_out = teacher(input_ids=t_ids, use_cache=True, return_dict=True)
        except TypeError as e:
            msg = str(e)
            if "position_embeddings" in msg and "missing" in msg:
                raise RuntimeError(
                    "DeepSeek-OCR2 remote code is not compatible with your installed `transformers` "
                    "(LlamaAttention.forward now requires `position_embeddings`).\n\n"
                    "解决方案（推荐其一）：\n"
                    "1) 在当前环境安装与 DeepSeek-OCR2 兼容的 transformers 版本（通常是较旧版本）。\n"
                    "   例如：`pip install -U 'transformers==4.39.3' 'tokenizers==0.19.1'`。\n"
                    "2) 使用官方 DeepSeek-OCR2 推荐的依赖版本组合（见其 README/requirements）。\n\n"
                    f"原始错误：{e}"
                ) from e
            raise
        t_past = _as_past_kv(t_out.past_key_values)
        num_layers_source = len(t_past)
        source_num_kv_heads = t_past[0][0].shape[1]
        source_head_dim = t_past[0][0].shape[3]

    proj_params = model_cfg["projector"]["params"]
    enable_visual = bool(proj_params.get("visual_projector", {}).get("enabled", True))
    enable_text = bool(proj_params.get("text_projector", {}).get("enabled", True))
    num_visual_prefix_tokens = int(proj_params.get("visual_projector", {}).get("num_visual_prefix_tokens", 128))

    # Split visual/text projector NN depth (and optionally hidden_dim) configs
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
        # fp32 master weights by default: bf16 params + AdamW at small lr don't update.
        dtype=projector_dtype_from_cfg(model_cfg),
        **visual_projector_kwargs_from_cfg(v_cfg, qwen.config),
    ).to(teacher_device)
    if args.init_checkpoint:
        state = torch.load(args.init_checkpoint, map_location="cpu", weights_only=True)
        projector.load_state_dict(state, strict=True)
        print(f"[train] initialised projector from {args.init_checkpoint}", flush=True)
    projector.train()

    for p in projector.parameters():
        p.requires_grad = True

    peak_lr = float(args.learning_rate if args.learning_rate is not None else train_cfg.get("learning_rate", 1e-5))
    opt = AdamW(projector.parameters(), lr=peak_lr, weight_decay=float(train_cfg.get("weight_decay", 0.0)))

    # ------------------------------------------------------------------
    # LR scheduler: cosine (default) or linear, with warmup_ratio fraction
    # of total optimizer-update steps. Without this the projector hits the
    # full LR from step 0, which is risky for a freshly-initialised network
    # injecting KV into a frozen 14B model.
    # ------------------------------------------------------------------
    def _make_scheduler(optimizer, train_cfg_local: Dict, total_updates_local: int):
        sched_kind = str(train_cfg_local.get("scheduler_type", "cosine")).lower()
        warmup_ratio = float(train_cfg_local.get("warmup_ratio", 0.05))
        warmup_steps = max(1, int(total_updates_local * warmup_ratio))

        def cosine_lr(step: int) -> float:
            if step < warmup_steps:
                return float(step) / float(max(1, warmup_steps))
            progress = float(step - warmup_steps) / float(max(1, total_updates_local - warmup_steps))
            return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

        def linear_lr(step: int) -> float:
            if step < warmup_steps:
                return float(step) / float(max(1, warmup_steps))
            progress = float(step - warmup_steps) / float(max(1, total_updates_local - warmup_steps))
            return max(0.0, 1.0 - progress)

        if sched_kind == "linear":
            lr_lambda = linear_lr
        else:
            lr_lambda = cosine_lr
        return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)

    # -------------------------
    # Dataset: JSONL or HF
    # -------------------------
    if args.train_jsonl:
        ds = JSONLVLDataset(args.train_jsonl)
    else:
        if not args.hf_repo_id:
            raise ValueError("Provide either --train_jsonl or --hf_repo_id for direct HF loading.")
        hf_cache_dir, img_cache = _resolve_hf_cache_dirs(args, cfg, output_dir)
        ds = HFDocVQADataset(
            repo_id=args.hf_repo_id,
            name=args.hf_name,
            split=args.hf_split,
            cache_dir=hf_cache_dir,
            image_cache_dir=img_cache,
            num_samples=args.hf_num_samples,
            prompt_template=args.hf_prompt_template,
        )
    batch_size = int(train_cfg.get("per_device_train_batch_size", 1))
    grad_accum = int(train_cfg.get("gradient_accumulation_steps", 1))
    num_epochs = int(args.num_epochs if args.num_epochs is not None else train_cfg.get("num_epochs", 1))
    save_steps = int(args.save_steps if args.save_steps is not None else train_cfg.get("save_steps", 200))
    # The JSONL groups all questions of one image together; iterating in file order makes
    # every accumulation window ~1-3 images and repeats the same loss bumps each epoch.
    shuffle = bool(train_cfg.get("shuffle", True)) and not args.no_shuffle
    seed = int(train_cfg.get("seed", 42))
    log_steps = int(train_cfg.get("log_steps", 10))

    teacher_base_size = int(train_cfg.get("teacher_image_base_size", 1024))
    teacher_image_size = int(train_cfg.get("teacher_image_size", 768))
    teacher_crop_mode = bool(train_cfg.get("teacher_crop_mode", True))

    alignment_strategy = str(model_cfg.get("alignment_strategy", "char_span_overlap"))
    fallback_alignment_strategy = str(model_cfg.get("fallback_alignment_strategy", "proportional"))
    prefill_with_visual = bool(model_cfg.get("prefill_with_visual", False))

    # -------------------------
    # Training loop (single-sample micro-batches)
    # -------------------------
    global_step = 0
    micro_step = 0  # counts micro-batches across epochs, so accumulation windows don't reset per epoch
    total_micro_steps = len(ds) * num_epochs
    opt.zero_grad(set_to_none=True)

    # Track average loss on optimizer steps (not micro-steps)
    running_loss_sum = 0.0
    running_loss_count = 0
    accum_loss_sum = 0.0
    accum_count = 0

    total_updates = math.ceil(total_micro_steps / max(1, grad_accum))
    pbar = tqdm(total=total_updates, desc="train", ncols=100)

    scheduler = _make_scheduler(opt, train_cfg, total_updates)

    print(
        f"[train] samples={len(ds)} epochs={num_epochs} shuffle={shuffle} grad_accum={grad_accum} "
        f"updates={total_updates} prefill_with_visual={prefill_with_visual} "
        f"visual_key_source={projector.visual_projector.key_source}",
        flush=True,
    )
    for epoch in range(num_epochs):
        order = list(range(len(ds)))
        if shuffle:
            random.Random(seed + epoch).shuffle(order)
        for i in order:
            sample = ds[i]

            # 1) teacher prefill (image + user_prompt) -> past_key_values
            _set_cuda_device_from_str(teacher_device)
            teacher_inputs = _deepseek_build_inputs_from_image_and_prompt(
                teacher_tokenizer=teacher_tok,
                image_file=sample.image_path,
                user_prompt=sample.user_prompt,
                base_size=teacher_base_size,
                image_size=teacher_image_size,
                crop_mode=teacher_crop_mode,
            )
            t_input_ids = teacher_inputs["input_ids"].to(teacher_device)
            # Move image tensors to teacher device; DeepSeek-OCR2 expects images on the same device as weights.
            t_images = []
            for (images_crop, images_ori) in teacher_inputs["images"]:
                t_images.append((images_crop.to(teacher_device), images_ori.to(teacher_device)))
            t_images_seq_mask = teacher_inputs["images_seq_mask"].to(teacher_device)  # (1,S) bool
            t_images_spatial_crop = teacher_inputs["images_spatial_crop"].to(teacher_device)

            with torch.no_grad():
                t_out = teacher(
                    input_ids=t_input_ids,
                    images=t_images,
                    images_seq_mask=t_images_seq_mask,
                    images_spatial_crop=t_images_spatial_crop,
                    use_cache=True,
                    return_dict=True,
                )
                teacher_past = _as_past_kv(t_out.past_key_values)

            # 2) qwen prefill (prompt only) -> past_key_values
            # IMPORTANT: prefill with prompt[:-1], keep the LAST prompt token as the first
            # input_ids fed to the decode step. This way logits at position 0 of the decode
            # input supervises resp[0] (instead of being unsupervised). Training and the
            # inference "kick-start" path are then aligned.
            q_prompt_ids_full = qwen_tok(sample.user_prompt, return_tensors="pt", add_special_tokens=False)["input_ids"].to(base_device)
            if q_prompt_ids_full.shape[1] < 1:
                # Degenerate empty prompt: fall back to old behaviour (no kick-start)
                q_prompt_ids = q_prompt_ids_full
                q_kick_id: Optional[torch.Tensor] = None
            else:
                q_prompt_ids = q_prompt_ids_full[:, :-1] if q_prompt_ids_full.shape[1] > 1 else q_prompt_ids_full[:, :1]
                # Re-derive kick-start so we always have at least one token to start decode with.
                q_kick_id = q_prompt_ids_full[:, -1:] if q_prompt_ids_full.shape[1] > 1 else None
            # Prefill at positions P..P+L-1 so RoPE matches the prompt's slot after the visual prefix.
            # With prefill_with_visual the prompt tokens also attend to the visual prefix (with grad).
            qwen_prompt_past, visual_prefix = prefill_qwen_prompt(
                projector,
                qwen,
                q_prompt_ids,
                teacher_past=teacher_past,
                images_seq_mask=t_images_seq_mask[0],
                prefill_with_visual=prefill_with_visual,
            )

            # 3) dual projector -> final past (on teacher_device for projector)
            final = projector.build_final_past(
                teacher_past=teacher_past,
                qwen_prompt_past=qwen_prompt_past,
                qwen_tokenizer=qwen_tok,
                teacher_tokenizer=teacher_tok,
                raw_user_prompt=sample.user_prompt,
                images_seq_mask=t_images_seq_mask[0],
                teacher_text_positions=teacher_inputs["text_positions"],
                teacher_text_segment=teacher_inputs["text_segment"],
                alignment_strategy=alignment_strategy,
                fallback_alignment_strategy=fallback_alignment_strategy,
                visual_prefix=visual_prefix,
            )

            # 4) response teacher-forcing on qwen with injected past_key_values
            # Tokenize response; loss only on response tokens
            resp_ids = qwen_tok(sample.target_response, return_tensors="pt", add_special_tokens=False)["input_ids"]
            # Append EOS so Qwen learns to stop (greedy_decode_from_past stops on eos_token_id).
            if qwen_tok.eos_token_id is not None:
                resp_ids = torch.cat([resp_ids, torch.tensor([[qwen_tok.eos_token_id]], dtype=resp_ids.dtype)], dim=1)

            # Prepend the prompt's last token (kick-start) so that resp[0] becomes a
            # supervised next-token target. With the shift-CE convention used by _ce_loss,
            #   logits[:, 0..R-1] supervises labels[:, 1..R] = resp_ids[0..R-1]
            # giving every response token (including resp[0]) a gradient through the
            # injected past_kv. Without this fix, resp[0] was never supervised.
            if q_kick_id is not None:
                resp_ids = resp_ids.to(base_device)
                kick_on_base = q_kick_id.to(base_device)
                input_ids = torch.cat([kick_on_base, resp_ids], dim=1)
                ignore_prefix = torch.full(
                    (resp_ids.shape[0], 1), fill_value=-100, dtype=resp_ids.dtype, device=base_device
                )
                labels = torch.cat([ignore_prefix, resp_ids], dim=1)
            else:
                input_ids = resp_ids.clone().to(base_device)
                labels = resp_ids.clone().to(base_device)

            # Move to base_device for qwen forward; move past to base_device too
            past_on_base = [(k.to(base_device), v.to(base_device)) for (k, v) in final.final_past]
            past_on_base = _to_dynamic_cache(past_on_base)

            # attention mask must include past length + current length
            past_len = past_on_base.get_seq_length()
            cur_len = input_ids.shape[1]
            attn_mask = torch.ones((1, past_len + cur_len), device=base_device, dtype=torch.long)

            out = qwen(
                input_ids=input_ids,
                attention_mask=attn_mask,
                past_key_values=past_on_base,
                use_cache=False,
                return_dict=True,
            )
            loss = _ce_loss(out.logits, labels, ignore_index=-100)

            micro_step += 1
            # The last window may be shorter than grad_accum; scale by its real size.
            window = min(grad_accum, total_micro_steps - ((micro_step - 1) // grad_accum) * grad_accum)
            (loss / window).backward()
            accum_loss_sum += float(loss.detach().item())
            accum_count += 1

            is_step = (micro_step % grad_accum) == 0 or micro_step == total_micro_steps
            if is_step:
                torch.nn.utils.clip_grad_norm_(projector.parameters(), float(train_cfg.get("max_grad_norm", 1.0)))
                opt.step()
                scheduler.step()
                opt.zero_grad(set_to_none=True)
                global_step += 1
                pbar.update(1)

                # Update running average on optimizer steps (mean over the accumulation window)
                step_loss = accum_loss_sum / max(1, accum_count)
                accum_loss_sum = 0.0
                accum_count = 0
                running_loss_sum += step_loss
                running_loss_count += 1
                avg_loss = running_loss_sum / max(1, running_loss_count)
                lr = float(opt.param_groups[0].get("lr", 0.0))

                # Always show live metrics; tqdm will render them on the same line.
                pbar.set_postfix(
                    {
                        "loss": f"{step_loss:.5f}",
                        "avg_loss": f"{avg_loss:.5f}",
                        "lr": f"{lr:.3e}",
                    }
                )

                # Optional: reset avg window every log interval
                if global_step % log_steps == 0:
                    running_loss_sum = 0.0
                    running_loss_count = 0

                if global_step % save_steps == 0:
                    _save_projector(projector, output_dir, global_step)

    _save_final(projector, output_dir)
    pbar.close()


if __name__ == "__main__":
    main()

