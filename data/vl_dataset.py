from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional


@dataclass
class VLSample:
    image_path: str
    user_prompt: str
    target_response: str
    sample_id: Optional[str] = None


class JSONLVLDataset:
    """
    Minimal JSONL dataset reader.

    Each line must have:
      - image_path
      - user_prompt
      - target_response
    """

    def __init__(self, jsonl_path: str):
        self.path = Path(jsonl_path)
        if not self.path.exists():
            raise FileNotFoundError(f"train_jsonl not found: {self.path}")

        # Build offsets for O(1) random access (ok for moderately sized JSONL)
        self._offsets: List[int] = []
        off = 0
        with self.path.open("rb") as f:
            for line in f:
                self._offsets.append(off)
                off += len(line)

    def __len__(self) -> int:
        return len(self._offsets)

    def __iter__(self) -> Iterator[VLSample]:
        for i in range(len(self)):
            yield self[i]

    def __getitem__(self, idx: int) -> VLSample:
        if idx < 0 or idx >= len(self):
            raise IndexError(idx)

        with self.path.open("rb") as f:
            f.seek(self._offsets[idx])
            line = f.readline().decode("utf-8")
        obj: Dict[str, object] = json.loads(line)

        image_path = str(obj.get("image_path", "") or "")
        user_prompt = str(obj.get("user_prompt", "") or "")
        target_response = str(obj.get("target_response", "") or "")
        sample_id = obj.get("id")
        if sample_id is not None:
            sample_id = str(sample_id)

        if not image_path or not user_prompt or not target_response:
            raise ValueError(f"Invalid sample at line {idx}: require image_path/user_prompt/target_response")

        return VLSample(
            image_path=image_path,
            user_prompt=user_prompt,
            target_response=target_response,
            sample_id=sample_id,
        )


class HFDocVQADataset:
    """
    Load DocVQA-like dataset directly from HuggingFace via `datasets.load_dataset`.

    It converts each item to the unified `VLSample(image_path, user_prompt, target_response)`.

    Requirements:
    - The dataset provides an image field (commonly named "image") that is either:
      - a PIL.Image.Image (datasets Image feature), or
      - a dict with a "path" key.
    - Provides question + answers fields (commonly "question" and "answers"/"answer").
    """

    def __init__(
        self,
        *,
        repo_id: str = "lmms-lab/DocVQA",
        name: Optional[str] = "DocVQA",
        split: str = "auto",
        cache_dir: Optional[str] = None,
        image_cache_dir: str = "hf_docvqa_images_cache",
        num_samples: Optional[int] = None,
        prompt_template: str = "Question: {question}\nAnswer: ",
        image_field: str = "image",
        question_field: str = "question",
        answers_field: str = "answers",
        answer_field_fallback: str = "answer",
        id_field: str = "docId",
        save_image_format: str = "png",
    ):
        try:
            from datasets import load_dataset
        except Exception as e:
            raise RuntimeError("Missing dependency: `datasets`. Install with `pip install datasets`.") from e

        self.repo_id = repo_id
        self.name = name
        self.split = split
        self.cache_dir = cache_dir
        self.num_samples = num_samples

        self.prompt_template = prompt_template
        self.image_field = image_field
        self.question_field = question_field
        self.answers_field = answers_field
        self.answer_field_fallback = answer_field_fallback
        self.id_field = id_field
        self.save_image_format = save_image_format.lower()

        self.image_cache_dir = Path(image_cache_dir)
        self.image_cache_dir.mkdir(parents=True, exist_ok=True)

        # Resolve split
        resolved_split = split
        if split == "auto":
            # Prefer train if exists; else validation; else test
            try:
                dd = load_dataset(repo_id, name, cache_dir=cache_dir)
                available = list(dd.keys()) if hasattr(dd, "keys") else []
            except Exception:
                available = []
            for cand in ("train", "validation", "test"):
                if cand in available:
                    resolved_split = cand
                    break
            if resolved_split == "auto":
                resolved_split = "validation"

        try:
            ds = load_dataset(repo_id, name, split=resolved_split, cache_dir=cache_dir)
        except ValueError as e:
            msg = str(e)
            if 'Unknown split "' in msg:
                # Provide a clearer message with available splits
                try:
                    dd = load_dataset(repo_id, name, cache_dir=cache_dir)
                    available = list(dd.keys()) if hasattr(dd, "keys") else []
                except Exception:
                    available = []
                raise ValueError(
                    f'Unknown split "{resolved_split}" for dataset {repo_id} (name={name}). '
                    f"Available splits: {available}. "
                    f"Pass --hf_split one of them (or use split='auto')."
                ) from e
            raise

        self.split = resolved_split
        if num_samples is not None:
            ds = ds.select(range(min(int(num_samples), len(ds))))
        self.ds = ds

    def __len__(self) -> int:
        return len(self.ds)

    def __iter__(self) -> Iterator[VLSample]:
        for i in range(len(self)):
            yield self[i]

    def _materialize_image_path(self, item: Dict[str, Any], idx: int, sample_id: Optional[str]) -> str:
        img = item.get(self.image_field)
        if img is None:
            raise ValueError(f"HF item missing image field '{self.image_field}'.")

        # Case 1: datasets Image may be represented as dict with "path"
        if isinstance(img, dict) and "path" in img and img["path"]:
            return str(img["path"])

        # Case 2: PIL.Image.Image
        try:
            from PIL import Image  # noqa: F401
        except Exception as e:
            raise RuntimeError("PIL is required to save HF Image objects. Install with `pip install pillow`.") from e

        # Some datasets return PIL.Image.Image directly
        if hasattr(img, "save"):
            sid = sample_id or f"idx{idx}"
            out_path = self.image_cache_dir / f"{sid}.{self.save_image_format}"
            # Avoid re-saving if already exists
            if not out_path.exists():
                img.save(out_path)
            return str(out_path)

        raise ValueError(f"Unsupported image value type: {type(img)} (field={self.image_field})")

    def __getitem__(self, idx: int) -> VLSample:
        item = self.ds[int(idx)]

        # id
        sample_id = item.get(self.id_field)
        if sample_id is not None:
            sample_id = str(sample_id)

        # question
        q = item.get(self.question_field)
        question = str(q).strip() if q is not None else ""
        if not question:
            raise ValueError(f"Empty question at idx={idx}. Field={self.question_field}")

        # answers
        answers = item.get(self.answers_field)
        if answers is None:
            answers = item.get(self.answer_field_fallback)

        target = ""
        if isinstance(answers, list) and answers:
            target = str(answers[0]).strip()
        elif isinstance(answers, str):
            target = answers.strip()
        elif answers is not None:
            # sometimes `answer` could be dict or other
            target = str(answers).strip()

        if not target:
            raise ValueError(f"Empty answer at idx={idx}. Fields tried: {self.answers_field}, {self.answer_field_fallback}")

        # image path (materialize if needed)
        image_path = self._materialize_image_path(item, idx, sample_id)

        user_prompt = self.prompt_template.format(question=question)

        return VLSample(
            image_path=image_path,
            user_prompt=user_prompt,
            target_response=target,
            sample_id=sample_id,
        )

