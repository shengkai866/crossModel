#!/usr/bin/env python3
"""
将本地 SP-DocVQA（与 DocVQA 类似）官方标注 JSON 转为 dual projector 训练用的 JSONL。

`train_dual_projector.py --train_jsonl ...` 要求每行字段：
  - image_path: 本地图片绝对路径
  - user_prompt: 与训练时 Qwen 侧前缀一致（默认含 "Question: ...\\nAnswer: "）
  - target_response: 答案字符串（取 answers 列表首项，与 HFDocVQADataset 一致）
  - id: 可选，questionId

官方 train/val JSON 结构为 { dataset_name, dataset_version, dataset_split, data: [ ... ] }；
每条 data 含 image（如 documents/xxx.png）、question、answers、questionId 等。
图片目录通常为扁平存放的 xxx.png，本脚本用 basename 与 image_dir 拼接。

test_v1.0.json 无 answers 字段，不能用于本 projector 监督训练，脚本会拒绝或需 --allow-no-answer（仅写出空 target，不推荐）。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple


def _first_answer(answers: Any) -> str:
    if answers is None:
        return ""
    if isinstance(answers, list) and answers:
        return str(answers[0]).strip()
    if isinstance(answers, str):
        return answers.strip()
    return str(answers).strip()


def _iter_samples(
    qa_json_path: Path,
    image_dir: Path,
    *,
    prompt_template: str,
    require_answer: bool,
) -> Iterable[Tuple[Dict[str, Any], Optional[str]]]:
    """
    Yields (record, error_message). error_message is None if ok.
    """
    obj = json.loads(qa_json_path.read_text(encoding="utf-8"))
    rows = obj.get("data")
    if not isinstance(rows, list):
        raise ValueError(f"Unexpected JSON shape in {qa_json_path}: expected key 'data' as list.")

    for item in rows:
        if not isinstance(item, dict):
            yield {}, "non-dict row"
            continue

        q = item.get("question")
        question = str(q).strip() if q is not None else ""
        if not question:
            yield item, "empty question"
            continue

        target = _first_answer(item.get("answers"))
        if require_answer and not target:
            yield item, "empty or missing answers"
            continue

        rel = item.get("image")
        if not rel:
            yield item, "missing image"
            continue

        img_path = image_dir / Path(str(rel)).name
        if not img_path.is_file():
            yield item, f"missing image file: {img_path}"
            continue

        if "{question}" not in prompt_template:
            yield item, "prompt_template must contain '{question}'"
            return

        user_prompt = prompt_template.format(question=question)

        rec = {
            "image_path": str(img_path.resolve()),
            "user_prompt": user_prompt,
            "target_response": target,
        }
        qid = item.get("questionId")
        if qid is not None:
            rec["id"] = str(qid)

        yield rec, None


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Build JSONL for ocr_to_qwen dual projector training from SP-DocVQA JSON.")
    p.add_argument(
        "--qa-json",
        type=Path,
        required=True,
        help="例如 train_v1.0_withQT.json 或 val_v1.0_withQT.json",
    )
    p.add_argument(
        "--image-dir",
        type=Path,
        required=True,
        help="解压后的图片目录，例如 .../ocr_data/spdocvqa_images",
    )
    p.add_argument(
        "--output",
        type=Path,
        required=True,
        help="输出 JSONL 路径（扩展名建议 .jsonl）",
    )
    p.add_argument(
        "--prompt-template",
        default="Question: {question}\nAnswer: ",
        help="与 train_dual_projector.py 默认 --hf_prompt_template 一致",
    )
    p.add_argument(
        "--skip-bad-rows",
        action="store_true",
        help="跳过无效行（空问题、缺图、无答案等），否则遇到错误即退出",
    )
    p.add_argument(
        "--skip-missing-image",
        action="store_true",
        help="缺图时跳过该行（需与 --skip-bad-rows 同用，或单独缺图也会报错）",
    )
    p.add_argument(
        "--allow-no-answer",
        action="store_true",
        help="允许无 answers（target 为空字符串）。仅用于调试；正式训练勿开",
    )
    p.add_argument(
        "--max-rows",
        type=int,
        default=None,
        help="最多写出多少条（调试用）",
    )
    args = p.parse_args(argv)

    qa_json_path: Path = args.qa_json.expanduser().resolve()
    image_dir: Path = args.image_dir.expanduser().resolve()
    out_path: Path = args.output.expanduser().resolve()

    if not qa_json_path.is_file():
        print(f"ERROR: qa-json not found: {qa_json_path}", file=sys.stderr)
        return 2
    if not image_dir.is_dir():
        print(f"ERROR: image-dir not found: {image_dir}", file=sys.stderr)
        return 2

    out_path.parent.mkdir(parents=True, exist_ok=True)

    require_answer = not bool(args.allow_no_answer)
    n_ok = 0
    n_skip = 0
    errors: List[str] = []

    with out_path.open("w", encoding="utf-8") as fout:
        for rec, err in _iter_samples(
            qa_json_path,
            image_dir,
            prompt_template=str(args.prompt_template),
            require_answer=require_answer,
        ):
            if err is not None:
                msg = err
                if isinstance(rec, dict) and rec.get("questionId") is not None:
                    msg = f"questionId={rec.get('questionId')}: {err}"
                errors.append(msg)

                skip_row = bool(args.skip_bad_rows) or (
                    bool(args.skip_missing_image) and "missing image file" in err
                )
                if skip_row:
                    n_skip += 1
                    continue
                print(f"ERROR: {msg}", file=sys.stderr)
                return 3
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n_ok += 1
            if args.max_rows is not None and n_ok >= int(args.max_rows):
                break

    print(f"Wrote {n_ok} lines to {out_path}")
    if n_skip:
        print(f"Skipped {n_skip} rows (see last few reasons below)")
        for line in errors[-10:]:
            print("  -", line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
