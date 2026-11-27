# Experiment Log: DeepSeek-OCR2 → Qwen2.5-14B KV-Cache Transfer

All training and evaluation runs of this project so far (May – October 2026), with the setup, the numbers, and what each run taught us. Every number below comes from the `metrics_*.txt` files in this directory or from the SLURM logs in `logs/`; job IDs are given so each result can be traced back.

## Summary

**Question.** Can a frozen text-only LLM (Qwen2.5-14B) answer questions about a document image it never sees, if a trained projector translates the KV cache of a frozen vision OCR model (DeepSeek-OCR2) into Qwen's cache?

**Answer so far.** Partly. The projector learns to carry *what kind of document* the page is (genre, institution, recurring names), but not *what the page says* word for word. DocVQA accuracy stays low: best ANLS 0.118, EM 0.064 on the full validation set.

| Stage | Job | Val ANLS (5,349 q) | Val EM | Image reliance (Δ loss, swapped image) |
|---|---|---|---|---|
| Pooled visual prefix (128 slots) | 27790263 | 0.076 | 0.038 | +0.17 |
| Full visual prefix (~1,100 tokens) | 27801205 | 0.095 | 0.048 | +0.32 |
| + OCR pretraining, 2 epochs (Plan B) | 27826833 | 0.102 | 0.057 | +0.45 |
| + OCR pretraining, 6 epochs total (Plan B long) | 27892639 → 27904876 | **0.118** | **0.064** | **+0.56** |

Each step in the table helped, and the model now clearly uses the image: swapping in another page's image drops ANLS from 0.128 to 0.058 on the 500-question ablation set. But the gain in absolute accuracy is small, and the OCR-pretraining signal is levelling off (Section 7.4).

---

## 1. Setup

### 1.1 Models

| Role | Model | Trained? |
|---|---|---|
| Sender (source / teacher) | DeepSeek-OCR2 (~3B, vision + text) | Frozen |
| Receiver (target / base) | Qwen2.5-14B (48 layers) | Frozen |
| Bridge | Dual projector (`models/dual_projector.py`) | **Only trained part** |

The dual projector has two parts:

- **Visual projector.** Maps DeepSeek-OCR2's per-layer KV at the image-token positions into a *visual prefix* for each of Qwen's 48 layers. Qwen then sees the prefix as if it were real tokens preceding the prompt.
- **Text projector.** Fuses DeepSeek-OCR2's KV for the question tokens into Qwen's own KV for the same question (C2C-style residual fusion over tokenizer-aligned positions, `char_span_overlap` alignment).

The final cache handed to Qwen is `[visual_prefix_kv ; text_fused_kv]`. Loss is computed only on the answer tokens.

### 1.2 Data

| Dataset | Size | Used for |
|---|---|---|
| SP-DocVQA train | 39,463 questions over 10,194 pages | DocVQA training |
| SP-DocVQA val | 5,349 questions over 1,286 pages | All evaluation |
| DeepSeek-OCR2 transcriptions of all 11,480 pages | 16,481 train / 2,210 val chunks (≤ 384 Qwen tokens each, ≤ 4 chunks per page) | OCR pretraining (Plan B, Section 7) |

The training target is the first answer in each question's answer list.

### 1.3 Training defaults

Same for every run unless stated: AdamW, peak LR 1e-4, cosine schedule with 5% warmup, weight decay 1e-4, batch 1 × gradient accumulation 16, grad-norm clip 1.0, projector in fp32, both LLMs in bf16. Hardware: one node with 2× L40S 46 GB (Qwen on GPU 0, DeepSeek-OCR2 + projector on GPU 1), about 13 s per optimizer update. The May prototype runs used 2× H100.

### 1.4 Evaluation protocol

- **Teacher-forced loss** on the gold answer (mean per-sample cross-entropy, nats/token).
- **Greedy decoding**, max 64 new tokens, then:
  - **EM**: exact match after lower-casing and whitespace normalization.
  - **contains**: gold answer appears inside the prediction.
  - **ANLS**: DocVQA-style normalized Levenshtein similarity, threshold 0.5.
- **Ablations** on the first 500 val questions, each compared per sample to the normal setting (`none`):

  | Ablation | What changes |
  |---|---|
  | `swap_image` | DeepSeek-OCR2 sees another sample's image |
  | `no_visual` | Visual prefix removed (text fusion kept) |
  | `no_text` | Text fusion removed (visual prefix kept) |
  | `prompt_only` | Plain Qwen, no projector at all |

  **Image reliance** = Δ loss under `swap_image`. If it is near 0, the model is not using the image.

> **Metric caveat.** ANLS here is computed against the *first* gold answer only. The official DocVQA ANLS takes the best match over all gold answers, so official numbers would be somewhat higher. Relative comparisons between runs are unaffected.

---

## 2. Timeline of all runs

| Dates | Job(s) | What | Outcome |
|---|---|---|---|
| May 9–27 | (no job IDs in logs) | Phase 0 prototype: first training and eval scripts | Training ran; evaluation was buggy (Section 3) |
| Sep 28–29 | 27790263 | Pooled-prefix model, full training (3 epochs) + eval | Val ANLS 0.076 |
| Sep 29 | 27798715, 27798964 | Re-eval (max 64 tokens) and ablations of the pooled model | Image reliance only +0.17 |
| Sep 29–30 | 27799140 | Overfit test, full-visual model, random 256 questions | Passed, but by memorizing questions |
| Sep 30 – Oct 2 | 27801205 | Full-visual pipeline: ambiguous overfit test + full training + eval + ablations | Overfit test passed properly; val ANLS 0.095 |
| Oct 2–3 | 27810962 | 4 projector variants, 5k questions × 1 epoch each | No clear winner |
| Oct 3–4 | 27822127, 27822128 | 2 variants at 20k questions | Still no clear winner |
| Oct 4 | 27826826, 27826831, 27826841 | Smoke tests: OCR generation, Plan B pipeline | One crash found and fixed |
| Oct 4–5 | 27826832 (array 0–7) | DeepSeek-OCR2 transcription of all 11,480 pages | Done, ~4 h per shard |
| Oct 5–7 | 27826833 | Plan B: OCR pretraining 2 epochs → DocVQA 2 epochs | Val ANLS 0.102, image reliance +0.45 |
| Oct 12–13 | 27892639 | Plan B long: 4 more OCR-pretraining epochs | Stage 1 done; job died before stage 2 |
| Oct 13–15 | 27904876 | Plan B long, continued: DocVQA stage + eval | **Val ANLS 0.118, image reliance +0.56** |

No runs since October 15.

---

## 3. Phase 0 — May prototype

The first implementation trained the dual projector with the pooled (128-slot) visual prefix on SP-DocVQA for 7,400 updates (3 epochs) on 2× H100.

| Run | Checkpoint | Eval result |
|---|---|---|
| First training run | `docvqa_hf_direct_dual_projector` | `ocr_eval_dual.log`: **mean loss = NaN** (some samples gave non-finite loss) |
| Second training run (`ocr.log`, ~21 h) | `docvqa_hf_direct_dual_projector2` | `ocr_eval_dual2.log`: mean loss 3.31; EM 0.000, "contains" 0.50 |

The "contains" score of 0.50 is an artifact, not a result. The evaluation decoded up to 512 tokens and shared one KV cache between the teacher-forced pass and greedy decoding, so the gold answer had already been written into the cache before decoding started. Predictions often start by repeating the gold answer and then ramble (for example, gold `0.28` → prediction `0.28 1975-06-30' A: Assistant: The 'actual' value per 1000 ...`).

**Takeaway.** These numbers are not comparable to anything later. All September and October runs use the corrected evaluation (Section 8, bug 2); the May checkpoints were never re-evaluated with it.

---

## 4. Phase 1 — Pooled visual prefix (128 slots)

**Config:** `configs/deepseek_ocr2_to_qwen25_14b_dual_projector.json`. 128 learned queries pool DeepSeek-OCR2's ~1,100 visual tokens into 128 prefix slots per layer. Projector checkpoint 3.8 GB (~957M parameters).

**Training (27790263):** 3 epochs, 7,400 updates, 26.5 h. Final running train loss ~2.3.

**Full validation (27798715, max 64 tokens):** loss 2.446, EM 0.038, contains 0.046, **ANLS 0.076**.

**Ablations (27798964, 500 val questions):**

| Ablation | EM | ANLS | Loss | Δ loss |
|---|---|---|---|---|
| none | 0.030 | 0.075 | 2.512 | – |
| swap_image | 0.028 | 0.058 | 2.681 | +0.17 |
| no_visual | 0.026 | 0.056 | 2.658 | +0.15 |
| no_text | 0.000 | 0.010 | 5.358 | +2.85 |
| prompt_only | 0.000 | 0.001 | 6.289 | +3.78 |

**What it shows.**
- The text projector does almost all the work. Without it, the loss more than doubles. Plain Qwen (`prompt_only`) doesn't even answer in the right format.
- The visual prefix contributes very little. Swapping or removing it changes loss by only ~0.15–0.17 nats and ANLS by ~0.02.
- The most common predictions are generic guesses that recur across documents: "10" (25×), "1" (13×), "the coca-cola company", "dr. robert shank".

**Conclusion:** pooling the page into 128 slots throws away most of what the page says. Next step: keep every visual token.

---

## 5. Phase 2 — Full visual prefix (no pooling)

**Config:** `configs/deepseek_ocr2_to_qwen25_14b_dual_projector_fullvis.json`. Every DeepSeek-OCR2 visual token becomes its own prefix position (~1,100 per page). Qwen's RoPE is applied to the projected keys at positions 0..M−1, so the prefix behaves like real preceding tokens.

### 5.1 Overfit sanity checks

Train on 256 training questions for 30 epochs, then evaluate on the same 256 with the right and a swapped image. If the pipeline can carry image content, swapping the image should destroy accuracy.

| Job | Subset | none EM / ANLS | swap_image EM / ANLS | Δ loss |
|---|---|---|---|---|
| 27799140 | Random 256 questions | 0.926 / 0.981 | 0.789 / 0.868 | +0.22 |
| 27801205 (step 1) | "Ambiguous" 256: 16 questions × 16 pages | 0.902 / 0.970 | **0.063 / 0.110** | **+2.04** |

- **Random subset.** It looks like a pass, but EM stays at 79% with the wrong image. Most DocVQA questions are unique, so the projector can memorize question → answer and ignore the image.
- **Ambiguous subset.** The 16 questions each appear with 16 different pages and 16 different answers, for example "what is the date mentioned in this letter?", "what is the page number?", "who is this letter from?", "what is the total?". The question alone can't determine the answer. Here swapping the image drops EM from 90% to 6%.

**Conclusion:** with the full prefix, the pipeline *can* carry page-specific information into Qwen, at least when memorizing a small set.

### 5.2 Full training (27801205, steps 2–4)

3 epochs, 7,400 updates, 27.5 h. Final running train loss ~1.9.

**Full validation:** loss 2.414, EM 0.048, contains 0.058, **ANLS 0.095** (pooled model: 0.076).

**Ablations (500 val questions):**

| Ablation | EM | ANLS | Loss | Δ loss |
|---|---|---|---|---|
| none | 0.050 | 0.092 | 2.466 | – |
| swap_image | 0.030 | 0.061 | 2.787 | +0.32 |
| no_visual | 0.034 | 0.074 | 2.719 | +0.25 |
| no_text | 0.006 | 0.022 | 3.927 | +1.46 |

**What it shows.**
- Image reliance roughly doubles (+0.17 → +0.32), and the visual prefix now carries more of the load: `no_text` loses less than before (Δ 2.85 → 1.46).
- A wrong image hurts more than no image (+0.32 vs +0.25). So the model is reading page-specific content from the prefix, not just a generic "there is a document" signal.
- Absolute accuracy is still low. The step from memorizing 256 pages to generalizing over 1,286 unseen pages is where it fails.

---

## 6. Phase 3 — Projector variants

Two design questions for the full-visual projector:

- **`key_source = v`**: project the prefix *keys* from DeepSeek's position-free V instead of its RoPE-rotated K. With K as the source, the same content gives a different vector at each position.
- **`prefill_with_visual = true`**: let the question tokens attend to the visual prefix while Qwen prefills the prompt. By default the prompt is prefilled without the image.

### 6.1 Short runs: 5,000 questions × 1 epoch each (27810962)

| Variant | Train loss* | Val loss | Swap loss | Image reliance | EM | ANLS | ANLS, swapped |
|---|---|---|---|---|---|---|---|
| base | 2.631 | 2.716 | 2.725 | +0.009 | 0.020 | 0.042 | 0.041 |
| keyv | 2.633 | 2.730 | 2.737 | +0.008 | 0.020 | 0.045 | 0.042 |
| prefill | 2.601 | 2.730 | 2.741 | +0.011 | 0.014 | 0.036 | 0.039 |
| keyv_prefill | 2.605 | 2.724 | 2.739 | +0.015 | 0.018 | 0.047 | 0.044 |

\* Mean step loss over the last 20% of updates. Evaluation on the first 500 val questions.

### 6.2 Longer runs: 20,000 questions × 1 epoch (27822127, 27822128)

| Variant | Train loss* | Val loss | Swap loss | Image reliance | EM | ANLS | ANLS, swapped |
|---|---|---|---|---|---|---|---|
| base | 2.297 | 2.578 | 2.685 | +0.107 | 0.020 | 0.051 | 0.048 |
| keyv_prefill | 2.272 | **2.548** | 2.642 | +0.094 | 0.020 | 0.049 | 0.045 |

**What it shows.**
- At 5k questions the projector barely uses the image in any variant (image reliance ≤ 0.015). Image use only appears with more data (~0.1 at 20k, ~0.3 at the full 39k × 3 epochs).
- `keyv_prefill` gives slightly lower validation loss, but the differences are within noise. Neither variant is clearly better.
- `keyv_prefill` was adopted for Plan B. The evidence for it is weak; it was not ablated again under OCR pretraining.

---

## 7. Phase 4 — Plan B: OCR pretraining before DocVQA

**Idea.** DocVQA answers are short and sparse, so they give little signal about *reading*. Instead, first train the projector so that Qwen, given only the visual prefix, reproduces the page's text (dense labels on every token). Then fine-tune on DocVQA starting from that projector.

**Config:** `configs/deepseek_ocr2_to_qwen25_14b_planb.json`. Full visual prefix, `key_source = v`, `prefill_with_visual = true`, and a **shared trunk**: one key MLP and one value MLP shared by all 48 target layers, with per-layer output heads. This cuts the visual projector from ~630M to ~112M parameters (checkpoint 3.8 GB → 1.76 GB).

### 7.1 Generating OCR labels (27826832, 8-way array)

DeepSeek-OCR2 "Free OCR." transcriptions of all 11,480 train + val pages: 8 shards × 1,435 pages, ~10 s/page, ~4 h per shard. A few pages hit the 4,096-token generation limit (68 train / 11 val pages) and were dropped. Long pages were cut into chunks of ≤ 384 Qwen tokens, at most 4 per page. Result: 16,481 train chunks and 2,210 val chunks.

### 7.2 Smoke tests (27826826, 27826831, 27826841)

- OCR generation on 3 pages: OK, ~5 s/page.
- Plan B pipeline on 3 pages: stage 1 trained, but stage 2 **crashed** with `io.UnsupportedOperation: File or stream is not seekable` in `data/vl_dataset.py`. The dataset seeks to line offsets, so it can't read from a pipe.
- After the fix, the second smoke test passed (`SMOKE2_OK`).

### 7.3 Plan B, 2 epochs of OCR pretraining (27826833)

| Stage | Updates | Time | Final running loss |
|---|---|---|---|
| 1. OCR pretraining (16,481 chunks × 2 epochs) | 2,061 | 7.9 h | 2.34 |
| 2. DocVQA (39,463 questions × 2 epochs), initialized from stage 1 | 4,933 | 17.8 h | 1.91 |

**Stage-1 check (300 val transcription chunks):** loss 1.671 with the right image, 1.754 with a swapped one: **Δ +0.08 nats/token**.

The generated transcriptions are fluent and look like the right kind of document (RJR tobacco memos, Nutrition Foundation letters, tables, conference flyers), but the actual text is mostly invented. EM on chunks is 0.

**Full validation:** loss 2.280, EM 0.057, contains 0.065, **ANLS 0.102**.

**Ablations (500 val questions):**

| Ablation | EM | ANLS | Loss | Δ loss |
|---|---|---|---|---|
| none | 0.050 | 0.095 | 2.312 | – |
| swap_image | 0.028 | 0.064 | 2.767 | +0.45 |
| no_visual | 0.022 | 0.034 | 2.951 | +0.64 |
| no_text | 0.006 | 0.030 | 4.540 | +2.23 |

### 7.4 Plan B long: 4 more epochs of OCR pretraining (27892639 → 27904876)

- **Stage 1 (27892639).** Initialized from the 2-epoch stage-1 checkpoint above and trained 4 more epochs (4,121 updates, 15.9 h). In total the projector got ~6 epochs of OCR pretraining.
- The job then **died silently** while scoring checkpoints, before stage 2. An `ERR` trap was added to `sbatch_planb_pipeline.sh` so the failing line is printed next time.
- **Stage 2 and evaluation (27904876).** Reused the stage-1 checkpoint (`SKIP_STAGE1`) and ran DocVQA for 2 epochs (4,933 updates, 18.0 h, final running loss 1.79).

**Stage-1 image reliance across checkpoints** (300 val chunks; `metrics_planb_stage1_curve_27892639.txt`):

| Checkpoint | Loss, right image | Loss, swapped | Image reliance |
|---|---|---|---|
| 2-epoch run, step 1000 | 1.709 | 1.758 | +0.049 |
| 2-epoch run, step 2000 | 1.671 | 1.754 | +0.083 |
| Long run, step 1000 (≈ epoch 3) | 1.897 | 1.909 | +0.012 |
| Long run, step 2000 | 1.653 | 1.774 | +0.122 |
| Long run, step 3000 | 1.628 | 1.787 | +0.159 |
| Long run, step 4000 | 1.625 | 1.798 | +0.173 |
| Long run, final (≈ epoch 6) | 1.625 | 1.799 | **+0.174** |

The dip at the long run's step 1000 matches the learning-rate re-warmup when training restarted. After that, image reliance keeps rising but flattens out around 0.17 nats/token, while the loss with the right image stops improving (1.628 → 1.625).

**Full validation:** loss 2.256, EM 0.064, contains 0.071, **ANLS 0.118**.

**Ablations (500 val questions):**

| Ablation | EM | ANLS | Loss | Δ loss |
|---|---|---|---|---|
| none | **0.068** | **0.128** | 2.297 | – |
| swap_image | 0.026 | 0.058 | 2.858 | **+0.56** |
| no_visual | 0.010 | 0.025 | 3.520 | +1.22 |
| no_text | 0.008 | 0.043 | 4.622 | +2.33 |

**What Plan B shows.**
- OCR pretraining helps, and more of it helps more: image reliance in DocVQA rises from 0.32 (no pretraining) to 0.45 (2 epochs) to 0.56 (6 epochs), and ANLS from 0.095 to 0.102 to 0.118.
- After pretraining, *removing* the prefix hurts far more than *swapping* it (Δ 1.22 vs 0.56; ANLS 0.025 vs 0.058). This is the reverse of Phase 2. Qwen now depends on the prefix, but a wrong page still provides much of what it uses: the genre and recurring entities common across DocVQA pages. This supports the "gist, not text" reading.
- Common predictions are still recurring guesses ("10", "1", "2", "william j. darby", "the nutrition foundation, inc.").

---

## 8. Bugs found and fixed

| # | Bug | Symptom | Fix |
|---|---|---|---|
| 1 | Visual projector used the **same tensor for K and V** | Each prefix token reduced to one linear combination of the source V, which Qwen's attention cannot use | Separate K and V output heads per target layer. The V head is zero-initialized, so Qwen starts out behaving exactly as with no prefix (`models/dual_projector.py`) |
| 2 | **Evaluation cache leak.** Qwen2 attention appends to a passed cache even with `use_cache=False`, so the teacher-forced pass wrote the gold answer into the cache that greedy decoding then started from | May eval: predictions start by repeating the gold answer; "contains" 0.50 with EM 0 | Separate `DynamicCache` copies for the teacher-forced pass and for decoding (`eval_dual_projector.py`) |
| 3 | Non-finite eval losses | May eval reported `mean_loss=nan` | Eval now counts non-finite and failed samples separately (`finite_n`, `failed_n`); all later evals report 0 failures |
| 4 | Overfit test could be passed without the image | Random 256-question subset: 79% EM with a swapped image | `SUBSET_MODE=ambiguous`: questions that recur with different pages and different answers |
| 5 | Dataset needs a seekable file | Plan B smoke test crashed in stage 2 (`io.UnsupportedOperation`) | Fixed; second smoke test passed |
| 6 | Pipeline died silently between steps | 27892639 stopped after stage 1 with no error message | `trap ... ERR` prints the failing line; stage 2 resumed with `SKIP_STAGE1` |

---

## 9. Findings

1. **Compression was the first bottleneck.** With 128 pooled slots the visual prefix barely mattered (image reliance +0.17, ANLS −0.02 when removed). Keeping all ~1,100 visual tokens doubled image reliance and raised ANLS from 0.076 to 0.095.
2. **The pipeline can carry page-specific content, but only memorizes it.** On 256 ambiguous questions it reaches 90% EM with the right image vs 6% with a swapped one. On unseen pages, accuracy stays around 5–7% EM.
3. **Image use needs a lot of data.** Image reliance is ~0.01 after 5k questions, ~0.1 after 20k, and ~0.3 after the full 39k × 3 epochs.
4. **OCR pretraining is the most effective change so far,** and longer pretraining helps more (ANLS 0.095 → 0.102 → 0.118). But in the OCR task itself, image reliance levels off at ~0.17 nats/token and the transcriptions are fluent but mostly invented.
5. **The frozen receiver learns gist, not text.** After OCR pretraining, Qwen relies heavily on the prefix (removing it costs 1.22 nats), but a swapped page still supplies much of what it uses (0.56 nats). Its transcriptions get the genre and institution right but not the words.
6. **Hypothesis for why.** C2C works between text models because each source token has a matching target token, so the projector only *corrects* KV entries the receiver already produced. A visual prefix has no such counterpart: the projector has to *synthesize* KV entries that a frozen receiver can read character by character. The results suggest a frozen receiver can pick up coarse semantics from synthesized entries but not verbatim content.
7. **Projector design details mattered less than expected.** `key_source=v` and `prefill_with_visual` changed results within noise. The shared trunk cut parameters by ~5× without any sign of hurting results (though this was never compared head to head).

---

## 10. Open questions and next steps

**Planned directions:**
1. **LoRA on Qwen's attention**, so the receiver can adapt to reading synthesized visual KV instead of keeping it fully frozen.
2. **Use the OCR transcription as the shared medium:** give Qwen DeepSeek-OCR2's transcription as text and apply C2C fusion over those aligned tokens, which is the setting where C2C is known to work.

**Gaps in the current evidence (suggested additions):**
- **Reference points are missing.** There is no number yet for (a) Qwen2.5-14B answering from the DeepSeek-OCR2 transcription in its prompt, or (b) DeepSeek-OCR2 answering DocVQA directly. These would show how far the projector is from a simple text pipeline.
- **Official ANLS** (best match over all gold answers) to make numbers comparable with published DocVQA results.
- **Single-variable ablations under Plan B:** `key_source`, `prefill_with_visual` and the shared trunk were all switched on together and never compared individually after OCR pretraining.
- **Run-to-run noise:** each configuration was trained once; differences of ~0.01 ANLS on 500 questions are within noise.

---

## Appendix: where things are

| What | Where |
|---|---|
| Metrics files | `metrics*.txt` in this directory (job ID in the file name; `metrics.txt` = 27798964) |
| SLURM logs | `logs/<job-name>-<jobid>.log` (not in git) |
| Pipelines | `sbatch_train_dual_projector.sh` (Phase 1), `sbatch_eval_dual_projector.sh`, `sbatch_overfit_dual_projector.sh`, `sbatch_fullvis_pipeline.sh` (Phase 2), `sbatch_compare_variants.sh` (Phase 3), `sbatch_ocr_transcripts.sh` + `sbatch_planb_pipeline.sh` (Phase 4) |
| Configs | `configs/` (pooled, fullvis, planb) |
| Checkpoints | `/scratch/drjieliu_root/drjieliu/shengkai/`: `deepseek_to_qwen` (Phase 1), `deepseek_to_qwen_fullvis` (Phase 2), `deepseek_to_qwen_compare` (Phase 3), `deepseek_to_qwen_planb` and `deepseek_to_qwen_planb_long` (Phase 4), `docvqa/checkpoints` (May). Scratch may be purged; copy anything worth keeping. |
| OCR transcriptions | `../ocr_data/spdocvqa_ocr/transcripts_shard{0..7}.jsonl`, `ocr_pretrain_{train,val}.jsonl` |
