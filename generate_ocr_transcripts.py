"""
Generate DeepSeek-OCR2 page transcriptions ("Free OCR.") for every unique image in one or more
projector JSONL files. These are the labels for stage-1 OCR pretraining of the visual projector
(make the frozen Qwen reproduce the page text from the visual prefix alone).

Output JSONL, one line per image:
  {"image_path": ..., "text": ..., "n_tokens": <DeepSeek tokens generated>, "hit_max": bool}

Sharding (--num_shards/--shard_id) splits the sorted unique image list, and an existing output
file is resumed (images already present are skipped), so a SLURM array task can be re-run.

Decoding is a plain greedy loop over the DeepSeek-OCR2 forward (same settings as its
infer(eval_mode=True): greedy, no_repeat_ngram_size=35) instead of HF generate(), which is
fragile with the remote code on this transformers version.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Set, Tuple

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import torch
from transformers import AutoModel

from ocr_to_qwen.DeepSeek_OCR_2_shim import build_deepseek_ocr2_inputs
from ocr_to_qwen.train_dual_projector import (
    _freeze,
    _load_json,
    _load_tokenizer_robust,
    _patch_transformers_llama_attention_symbols,
    _set_cuda_device_from_str,
)


def _unique_images(jsonl_paths: List[str]) -> List[str]:
    images: Set[str] = set()
    for p in jsonl_paths:
        with open(p, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    images.add(json.loads(line)["image_path"])
    return sorted(images)


def _done_images(out_path: Path) -> Set[str]:
    done: Set[str] = set()
    if out_path.exists():
        with open(out_path, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    done.add(json.loads(line)["image_path"])
                except (json.JSONDecodeError, KeyError):
                    continue  # partial last line from a killed run
    return done


@torch.no_grad()
def _greedy_ocr(
    teacher,
    teacher_tok,
    image_path: str,
    *,
    prompt: str,
    device: str,
    base_size: int,
    image_size: int,
    crop_mode: bool,
    max_new_tokens: int,
    no_repeat_ngram_size: int,
) -> Tuple[str, int, bool]:
    inputs = build_deepseek_ocr2_inputs(
        teacher_tokenizer=teacher_tok,
        image_file=image_path,
        user_prompt=prompt,
        base_size=base_size,
        image_size=image_size,
        crop_mode=crop_mode,
    )
    images = [(c.to(device), o.to(device)) for (c, o) in inputs["images"]]
    out = teacher(
        input_ids=inputs["input_ids"].to(device),
        images=images,
        images_seq_mask=inputs["images_seq_mask"].to(device),
        images_spatial_crop=inputs["images_spatial_crop"].to(device),
        use_cache=True,
        return_dict=True,
    )
    eos = teacher_tok.eos_token_id
    n = int(no_repeat_ngram_size)
    # (n-1)-gram -> tokens that already followed it, for O(1) no-repeat-ngram blocking.
    seen_ngrams: Dict[Tuple[int, ...], Set[int]] = {}
    gen: List[int] = []
    hit_max = True
    for _ in range(int(max_new_tokens)):
        logits = out.logits[0, -1].float()
        if n > 0 and len(gen) >= n - 1:
            banned = seen_ngrams.get(tuple(gen[len(gen) - (n - 1):]))
            if banned:
                logits[list(banned)] = float("-inf")
        nxt = int(logits.argmax().item())
        if eos is not None and nxt == int(eos):
            hit_max = False
            break
        gen.append(nxt)
        if n > 0 and len(gen) >= n:
            seen_ngrams.setdefault(tuple(gen[-n:-1]), set()).add(gen[-1])
        # Decode step: a single token skips the image branch; positions follow the cache length.
        out = teacher(
            input_ids=torch.tensor([[nxt]], device=device),
            past_key_values=out.past_key_values,
            use_cache=True,
            return_dict=True,
        )
    text = teacher_tok.decode(gen, skip_special_tokens=True).strip()
    return text, len(gen), hit_max


def main() -> None:
    ap = argparse.ArgumentParser(description="DeepSeek-OCR2 'Free OCR.' transcriptions for stage-1 pretraining labels")
    ap.add_argument("--config", required=True, help="Projector config (teacher_model + teacher image settings)")
    ap.add_argument("--jsonl", nargs="+", required=True, help="Projector JSONL file(s); unique image_path values are transcribed")
    ap.add_argument("--out_jsonl", required=True)
    ap.add_argument("--num_shards", type=int, default=1)
    ap.add_argument("--shard_id", type=int, default=0)
    ap.add_argument("--limit", type=int, default=None, help="Only the first N images of this shard (smoke test)")
    ap.add_argument("--prompt", default="Free OCR. ")
    ap.add_argument("--max_new_tokens", type=int, default=4096)
    ap.add_argument("--no_repeat_ngram_size", type=int, default=35)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    _patch_transformers_llama_attention_symbols()
    cfg = _load_json(args.config)
    model_cfg, train_cfg = cfg["model"], cfg.get("training", {})
    base_size = int(train_cfg.get("teacher_image_base_size", 1024))
    image_size = int(train_cfg.get("teacher_image_size", 768))
    crop_mode = bool(train_cfg.get("teacher_crop_mode", True))

    images = _unique_images(args.jsonl)
    shard = images[args.shard_id :: args.num_shards]
    if args.limit is not None:
        shard = shard[: args.limit]
    out_path = Path(args.out_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = _done_images(out_path)
    todo = [p for p in shard if p not in done]
    print(
        f"[ocr] unique_images={len(images)} shard={args.shard_id}/{args.num_shards} size={len(shard)} "
        f"done={len(shard) - len(todo)} todo={len(todo)} out={out_path}",
        flush=True,
    )
    if not todo:
        return

    _set_cuda_device_from_str(args.device)  # remote code calls .cuda() without a device
    teacher_path = str(model_cfg["teacher_model"])
    teacher_tok = _load_tokenizer_robust(teacher_path, trust_remote_code=True, prefer_slow=True)
    teacher = AutoModel.from_pretrained(teacher_path, torch_dtype=torch.bfloat16, trust_remote_code=True).to(args.device)
    teacher.eval()
    _freeze(teacher)

    t0 = time.time()
    n_tok_total = 0
    with open(out_path, "a", encoding="utf-8") as f:
        for i, image_path in enumerate(todo):
            try:
                text, n_tok, hit_max = _greedy_ocr(
                    teacher,
                    teacher_tok,
                    image_path,
                    prompt=args.prompt,
                    device=args.device,
                    base_size=base_size,
                    image_size=image_size,
                    crop_mode=crop_mode,
                    max_new_tokens=args.max_new_tokens,
                    no_repeat_ngram_size=args.no_repeat_ngram_size,
                )
            except Exception as exc:  # keep going; a missing line is retried on resume
                print(f"[ocr] FAILED {image_path}: {type(exc).__name__}: {exc}", flush=True)
                continue
            n_tok_total += n_tok
            f.write(json.dumps({"image_path": image_path, "text": text, "n_tokens": n_tok, "hit_max": hit_max}, ensure_ascii=False) + "\n")
            f.flush()
            if i < 3 or (i + 1) % 25 == 0:
                el = time.time() - t0
                print(
                    f"[ocr] {i + 1}/{len(todo)} {el / (i + 1):.1f}s/img {n_tok_total / max(el, 1e-6):.0f} tok/s "
                    f"last: n_tokens={n_tok} hit_max={hit_max} text={text[:100]!r}",
                    flush=True,
                )
    print(f"[ocr] done shard {args.shard_id}: {len(todo)} images in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
