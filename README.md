# DeepSeek-OCR2 → Qwen2.5-14B Dual-Projector Training Code (New Implementation)

This directory contains a **new** set of training/inference scripts that implement the setup described in `ocr_to_qwen.md`:

- **Teacher / Sharer / Source**: DeepSeek-OCR2 (visual + text KV-cache)
- **Base / Receiver / Target**: Qwen2.5-14B (generates the final response)
- **Trained only**: Visual Projector + Text Projector (plus their resamplers / gates / dynamic weights)
- **Frozen**: DeepSeek-OCR2 and Qwen2.5-14B
- **Final KV** concatenation order is fixed as: `[visual_prefix_kv ; text_fused_kv]`
- **Loss** is computed only on `target_response` (not on the prompt / visual prefix)

## Directory Structure

```text
ocr_to_qwen/
  configs/
    deepseek_ocr2_to_qwen25_14b_dual_projector.json
  data/
    vl_dataset.py
  models/
    dual_projector.py
  utils/
    layer_mapping.py
    token_alignment.py
  train_dual_projector.py
  infer_dual_projector.py
```

## Data Format (Minimal Convention)

The training script reads a JSONL file with one sample per line:

```json
{"image_path": "/abs/or/rel/path.jpg", "user_prompt": "What is the total amount in the table in the image?", "target_response": "The total amount is 1234.56."}
```

You can optionally include an `id` field in each JSON line for tracking.

## Training

```bash
python ocr_to_qwen/train_dual_projector.py \
  --config ocr_to_qwen/configs/deepseek_ocr2_to_qwen25_14b_dual_projector.json \
  --train_jsonl /path/to/train.jsonl \
  --output_dir checkpoints/ocr2_to_qwen25_14b_dual_projector
```

## Inference (Single Sample)

```bash
python ocr_to_qwen/infer_dual_projector.py \
  --config ocr_to_qwen/configs/deepseek_ocr2_to_qwen25_14b_dual_projector.json \
  --checkpoint_dir checkpoints/ocr2_to_qwen25_14b_dual_projector/final \
  --image_file /path/to/img.png \
  --user_prompt "<|grounding|>Convert the document to markdown."
```

## Preparing / Downloading Test-Case Images

You can write test questions and image URLs into a JSONL file, then download all images locally in one step and produce a Markdown report.

### A) Sample from the HuggingFace DocVQA test split

```bash
python ocr_to_qwen/run_test_cases.py \
  --hf_repo_id lmms-lab/DocVQA \
  --hf_name DocVQA \
  --hf_split test \
  --hf_limit 20 \
  --image_out_dir local/test_case_images \
  --out_jsonl local/test_cases.resolved.jsonl \
  --out_report_md local/test_cases.report.md
```

### B) Use your own JSONL

See `ocr_to_qwen/test_cases.example.jsonl`:

```bash
python ocr_to_qwen/run_test_cases.py \
  --cases_jsonl ocr_to_qwen/test_cases.example.jsonl \
  --image_out_dir local/test_case_images \
  --out_jsonl local/test_cases.resolved.jsonl \
  --out_report_md local/test_cases.report.md
```

## Notes

- This code **does not modify** any existing scripts/modules in the repository; it only adds new files under `ocr_to_qwen/`.
- The DeepSeek-OCR2 image preprocessing and the construction of `images_seq_mask` / `images_spatial_crop` follow the same approach as the `infer` part of its `modeling_deepseekocr2.py` (but are reimplemented here).
