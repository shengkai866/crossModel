from __future__ import annotations

import importlib
import importlib.util
import math
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Tuple

import torch


@lru_cache(maxsize=1)
def _load_deepseek_ocr2_modeling_module():
    """
    DeepSeek-OCR2 源码目录名包含 `-`，不能直接作为 python package import。
    这里用 importlib 从文件路径加载它的 `modeling_deepseekocr2.py`，复用其预处理实现。
    """
    repo_root = Path(__file__).resolve().parents[1]
    pkg_dir = repo_root / "DeepSeek-OCR-2"
    mod_path = pkg_dir / "modeling_deepseekocr2.py"
    if not mod_path.exists():
        raise FileNotFoundError(f"Cannot find DeepSeek-OCR-2 modeling file: {mod_path}")

    # Create a synthetic package so that relative imports like `.modeling_deepseekv2` work.
    # We import as: deepseek_ocr2_local.modeling_deepseekocr2
    pkg_name = "deepseek_ocr2_local"
    if pkg_name not in importlib.sys.modules:
        pkg = importlib.util.module_from_spec(importlib.machinery.ModuleSpec(pkg_name, loader=None))
        pkg.__path__ = [str(pkg_dir)]  # type: ignore[attr-defined]
        importlib.sys.modules[pkg_name] = pkg

    full_name = f"{pkg_name}.modeling_deepseekocr2"
    spec = importlib.util.spec_from_file_location(full_name, str(mod_path), submodule_search_locations=[str(pkg_dir)])
    if spec is None or spec.loader is None:
        raise RuntimeError("Failed to create spec for DeepSeek-OCR-2 modeling module")

    module = importlib.util.module_from_spec(spec)
    module.__package__ = pkg_name
    # Patch transformers llama symbol compat before executing module code.
    try:
        import inspect
        from transformers.models.llama import modeling_llama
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
    except Exception:
        pass
    importlib.sys.modules[full_name] = module
    spec.loader.exec_module(module)  # type: ignore[attr-defined]
    return module


def build_deepseek_ocr2_inputs(
    *,
    teacher_tokenizer,
    image_file: str,
    user_prompt: str,
    base_size: int = 1024,
    image_size: int = 768,
    crop_mode: bool = True,
) -> Dict[str, torch.Tensor]:
    """
    按 DeepSeek-OCR2 `infer()` 的等价逻辑，为单样本构造模型 forward 所需输入。

    返回 dict：
      - input_ids: (1, S) long
      - images: [(images_crop, images_ori)]  (两者都是 float tensor, bf16/fp16/fp32 取决于 transform)
      - images_seq_mask: (1, S) bool
      - images_spatial_crop: (N, 2) long
      - text_positions: (L,) long, positions of the prompt-segment tokens in input_ids
      - text_segment: str, the prompt segment string that was tokenized
    """
    m = _load_deepseek_ocr2_modeling_module()

    # Build conversation in the same "plain" SFT format used by infer()
    # Ensure it contains <image> token.
    prompt = f"<image>\n{user_prompt}"
    conversation = [
        {
            "role": "<|User|>",
            "content": prompt,
            "images": [image_file],
        },
        {"role": "<|Assistant|>", "content": ""},
    ]

    # DeepSeek helpers
    format_messages = getattr(m, "format_messages")
    load_pil_images = getattr(m, "load_pil_images")
    text_encode = getattr(m, "text_encode")
    BasicImageTransform = getattr(m, "BasicImageTransform")
    dynamic_preprocess = getattr(m, "dynamic_preprocess")
    ImageOps = getattr(m, "ImageOps")

    rendered = format_messages(conversations=conversation, sft_format="plain", system_prompt="")
    images = load_pil_images(conversation)
    if not images:
        raise ValueError("No image loaded for DeepSeek-OCR2 input construction.")

    patch_size = 16
    downsample_ratio = 4

    image_transform = BasicImageTransform(
        mean=(0.5, 0.5, 0.5),
        std=(0.5, 0.5, 0.5),
        normalize=True,
    )

    image_token = "<image>"
    image_token_id = 128815
    text_splits = rendered.split(image_token)

    images_list: List[torch.Tensor] = []
    images_crop_list: List[torch.Tensor] = []
    images_seq_mask: List[bool] = []
    tokenized_str: List[int] = []
    images_spatial_crop: List[List[int]] = []

    for text_sep, image in zip(text_splits, images):
        tokenized_sep = text_encode(teacher_tokenizer, text_sep, bos=False, eos=False)
        tokenized_str += tokenized_sep
        images_seq_mask += [False] * len(tokenized_sep)

        if crop_mode:
            if image.size[0] <= image_size and image.size[1] <= image_size:
                crop_ratio = [1, 1]
                images_crop_raw = []
            else:
                images_crop_raw, crop_ratio = dynamic_preprocess(image, image_size=image_size)

            global_view = ImageOps.pad(
                image,
                (base_size, base_size),
                color=tuple(int(x * 255) for x in image_transform.mean),
            )
            images_list.append(image_transform(global_view).to(torch.bfloat16))

            width_crop_num, height_crop_num = int(crop_ratio[0]), int(crop_ratio[1])
            images_spatial_crop.append([width_crop_num, height_crop_num])

            if width_crop_num > 1 or height_crop_num > 1:
                for img_crop in images_crop_raw:
                    images_crop_list.append(image_transform(img_crop).to(torch.bfloat16))

            num_queries = math.ceil((image_size // patch_size) / downsample_ratio)
            num_queries_base = math.ceil((base_size // patch_size) / downsample_ratio)

            tokenized_image = ([image_token_id] * num_queries_base) * num_queries_base
            tokenized_image += [image_token_id]
            if width_crop_num > 1 or height_crop_num > 1:
                tokenized_image += ([image_token_id] * (num_queries * width_crop_num)) * (num_queries * height_crop_num)

            tokenized_str += tokenized_image
            images_seq_mask += [True] * len(tokenized_image)

        else:
            # no-crop: resize/pad to image_size, add num_queries^2 + 1 image tokens
            if image_size <= 768:
                image = image.resize((image_size, image_size))
            global_view = ImageOps.pad(
                image,
                (image_size, image_size),
                color=tuple(int(x * 255) for x in image_transform.mean),
            )
            images_list.append(image_transform(global_view).to(torch.bfloat16))

            images_spatial_crop.append([1, 1])
            num_queries = math.ceil((image_size // patch_size) / downsample_ratio)
            tokenized_image = ([image_token_id] * num_queries) * num_queries
            tokenized_image += [image_token_id]
            tokenized_str += tokenized_image
            images_seq_mask += [True] * len(tokenized_image)

    # last text split (the user prompt segment: "\n" + user_prompt.rstrip())
    text_segment = text_splits[-1]
    text_start = len(tokenized_str)
    tokenized_sep = text_encode(teacher_tokenizer, text_segment, bos=False, eos=False)
    tokenized_str += tokenized_sep
    images_seq_mask += [False] * len(tokenized_sep)

    # add BOS (infer uses bos_id=0)
    tokenized_str = [0] + tokenized_str
    images_seq_mask = [False] + images_seq_mask
    text_start += 1
    text_positions = torch.arange(text_start, text_start + len(tokenized_sep), dtype=torch.long)

    input_ids = torch.tensor(tokenized_str, dtype=torch.long).unsqueeze(0)
    images_seq_mask_t = torch.tensor(images_seq_mask, dtype=torch.bool).unsqueeze(0)

    if not images_list:
        images_ori = torch.zeros((1, 3, image_size, image_size), dtype=torch.bfloat16)
        images_spatial_crop_t = torch.zeros((1, 2), dtype=torch.long)
        images_crop = torch.zeros((1, 3, base_size, base_size), dtype=torch.bfloat16)
    else:
        images_ori = torch.stack(images_list, dim=0)
        images_spatial_crop_t = torch.tensor(images_spatial_crop, dtype=torch.long)
        if images_crop_list:
            images_crop = torch.stack(images_crop_list, dim=0)
        else:
            images_crop = torch.zeros((1, 3, base_size, base_size), dtype=torch.bfloat16)

    images_arg = [(images_crop, images_ori)]

    return {
        "input_ids": input_ids,
        "images": images_arg,
        "images_seq_mask": images_seq_mask_t,
        "images_spatial_crop": images_spatial_crop_t,
        # Prompt-segment tokens only (no BOS): absolute positions in input_ids and the
        # exact string tokenized there, for text KV extraction + char-span alignment.
        "text_positions": text_positions,
        "text_segment": text_segment,
    }

