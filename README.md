# DeepSeek-OCR2 → Qwen2.5-14B 双 Projector 训练代码（全新实现）

本目录下是一套**全新的**训练/推理脚本，用于实现 `ocr_to_qwen.md` 中描述的：

- **Teacher / Sharer / Source**：DeepSeek-OCR2（视觉 + 文本 KV-cache）
- **Base / Receiver / Target**：Qwen2.5-14B（最终生成 response）
- **只训练**：Visual Projector + Text Projector（以及各自的 resampler/gates/dynamic weights）
- **冻结**：DeepSeek-OCR2 与 Qwen2.5-14B
- **Final KV** 拼接顺序固定为：`[visual_prefix_kv ; text_fused_kv]`
- **Loss** 只计算 `target_response`（不在 prompt/visual prefix 上计算）

## 目录结构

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

## 数据格式（最小约定）

训练脚本读取一个 JSONL 文件，每行一个样本：

```json
{"image_path": "/abs/or/rel/path.jpg", "user_prompt": "图片中表格的总金额是多少？", "target_response": "总金额为 1234.56 元。"}
```

你也可以在 JSON 里提供 `id` 字段用于追踪（可选）。

## 运行训练

```bash
python ocr_to_qwen/train_dual_projector.py \
  --config ocr_to_qwen/configs/deepseek_ocr2_to_qwen25_14b_dual_projector.json \
  --train_jsonl /path/to/train.jsonl \
  --output_dir checkpoints/ocr2_to_qwen25_14b_dual_projector
```

## 运行推理（单样本）

```bash
python ocr_to_qwen/infer_dual_projector.py \
  --config ocr_to_qwen/configs/deepseek_ocr2_to_qwen25_14b_dual_projector.json \
  --checkpoint_dir checkpoints/ocr2_to_qwen25_14b_dual_projector/final \
  --image_file /path/to/img.png \
  --user_prompt "<|grounding|>Convert the document to markdown."
```

## 准备/下载测试用例图片（test cases）

你可以把测试问题与图片地址写成 JSONL，然后一键把图片下载到本地，并输出一份 Markdown 报告。

### A) 从 HuggingFace 的 DocVQA test split 抽取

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

### B) 用你自己写的 JSONL

参考 `ocr_to_qwen/test_cases.example.jsonl`：

```bash
python ocr_to_qwen/run_test_cases.py \
  --cases_jsonl ocr_to_qwen/test_cases.example.jsonl \
  --image_out_dir local/test_case_images \
  --out_jsonl local/test_cases.resolved.jsonl \
  --out_report_md local/test_cases.report.md
```

## 备注

- 这套代码**不修改**仓库中任何已有脚本/模块；仅在 `ocr_to_qwen/` 下新增文件。
- DeepSeek-OCR2 的 image 预处理与 `images_seq_mask/images_spatial_crop` 构造逻辑，复用了其 `modeling_deepseekocr2.py` 中 `infer` 部分的等价实现思路（但这里是重新写的实现）。

