# DeepSeek-OCR2 → Qwen2.5-14B 双 Projector 训练任务说明

## 0. 任务目的

本任务的目标是：在当前 C2C 项目代码基础上，实现一套专门用于 **DeepSeek-OCR2 到 Qwen2.5-14B** 的 Cache-to-Cache projector 训练与推理代码。

当前项目已有的 C2C 逻辑主要用于 **text-to-text LLM 之间的 KV-cache 传递**。例如：

```text
Teacher / Sharer / Source model = Qwen2.5-14B
Base / Receiver / Target model  = Qwen2.5-Coder-14B
```

这类任务中，两个模型输入的都是文本，因此通常只需要一个 projector：

```text
source text KV-cache + target text KV-cache
    -> token alignment
    -> projector / fuser
    -> target fused text KV-cache
```

但是本任务不同：

```text
Teacher / Sharer / Source model = DeepSeek-OCR2
Base / Receiver / Target model  = Qwen2.5-14B
```

DeepSeek-OCR2 是 OCR / vision-language model，它不仅有 text tokens，还会从 image 中产生 **visual causal-flow tokens**。这些 visual tokens 携带图像内容、文档 layout、reading order、表格结构、公式结构等视觉语义信息。

因此，DeepSeek-OCR2 → Qwen2.5-14B 不能只使用普通 text-to-text C2C projector。这里需要实现一个 **双 projector 架构**：

1. **Visual Projector**  
   将 DeepSeek-OCR2 的 visual causal-flow KV-cache 映射成 Qwen2.5-14B 可用的 visual prefix KV-cache。

2. **Text Projector**  
   对 DeepSeek-OCR2 和 Qwen2.5-14B 的用户文本 prompt 进行 token alignment，然后将 DeepSeek-OCR2 的 text KV-cache 融合到 Qwen2.5-14B 的 text KV-cache 中。

最终将两个 projector 的输出拼接起来，作为 Qwen2.5-14B 的 final KV-cache，并用这个 final KV-cache 进行 response 训练和推理。

核心目标可以概括为：

```text
DeepSeek-OCR2 visual KV
    -> Visual Projector
    -> Qwen visual prefix KV

DeepSeek-OCR2 text KV + Qwen text KV
    -> Text Alignment
    -> Text Projector
    -> Qwen text fused KV

Final Qwen KV
    = [Qwen visual prefix KV ; Qwen text fused KV]

Qwen2.5-14B uses Final Qwen KV to predict target_response.
Only the two projectors are trained.
```

---

## 1. 模型角色定义

请严格按照 C2C 的角色定义：

```text
Sharer / Teacher / Source model = DeepSeek-OCR2
Receiver / Base / Target model  = Qwen2.5-14B
```

含义如下：

| 名称 | 模型 | 作用 |
|---|---|---|
| Teacher / Sharer / Source | DeepSeek-OCR2 | 提供 image + prompt 的 visual/text KV-cache |
| Base / Receiver / Target | Qwen2.5-14B | 最终生成 target response |
| Projector | 新增双 projector | 将 DeepSeek-OCR2 的 KV-cache 映射到 Qwen2.5-14B 的 KV-cache 空间 |

训练时需要冻结：

```text
DeepSeek-OCR2
Qwen2.5-14B
```

只训练：

```text
Visual Projector
Text Projector
resampler parameters
layer gates
dynamic weighting modules
```

---

## 2. 为什么需要两个 Projector

普通 text-to-text C2C 只需要一个 projector，因为 source 和 target 都只有文本 token。

但是 DeepSeek-OCR2 的输入结构是：

```text
[image] + [user_prompt]
```

它内部会产生两类 cache：

```text
1. visual causal-flow token KV-cache
2. text prompt token KV-cache
```

而 Qwen2.5-14B 的输入是：

```text
[user_prompt]
```

它只有 text prompt KV-cache。

因此两边的信息结构不对称：

```text
DeepSeek-OCR2:
    visual KV-cache
    text KV-cache

Qwen2.5-14B:
    text KV-cache
```

所以需要两个 projector：

```text
Visual Projector:
    DeepSeek-OCR2 visual KV-cache
        -> Qwen visual prefix KV-cache

Text Projector:
    DeepSeek-OCR2 text KV-cache + Qwen text KV-cache
        -> Qwen text fused KV-cache
```

最后拼接：

```text
Final Qwen KV-cache
    = [visual prefix KV ; text fused KV]
```

---

## 3. 配置文件格式要求

请保持当前项目已有的 JSON 配置风格。

当前项目已有配置格式类似：

```json
{
  "model": {
    "include_response": true,
    "base_model": "/path/to/Qwen2.5-coder-14B",
    "teacher_model": "/path/to/Qwen2.5-14B",
    "device_layout": "2gpu",
    "is_do_alignment": true,
    "alignment_strategy": "first",
    "projector": {
      "type": "AllInOneProjector",
      "params": {
        "hidden_dim": 1024,
        "num_layers": 3,
        "dropout": 0.1
      }
    },
    "mapping": "last_aligned"
  }
}
```

请在这个风格基础上新增一种 projector 类型：

```text
DeepSeekOCR2ToQwen25DualProjector
```

这个 projector 内部包含：

```text
visual_projector
text_projector
final_cache_builder
```

建议新增配置如下：

```json
{
  "model": {
    "include_response": true,

    "base_model": "/nfs/turbo/umms-drjieliu/proj/C2C_Deepseek_OCR/projector/C2C/Qwen_models/Qwen2.5-14B",
    "teacher_model": "/nfs/turbo/umms-drjieliu/proj/C2C_Deepseek_OCR/projector/C2C/DeepSeek_models/DeepSeek-OCR2",

    "base_model_role": "receiver",
    "teacher_model_role": "sharer",

    "device_layout": "2gpu",

    "is_do_alignment": true,
    "alignment_strategy": "char_span_overlap",
    "fallback_alignment_strategy": "first",

    "mapping": "last_aligned",

    "projector": {
      "type": "DeepSeekOCR2ToQwen25DualProjector",
      "params": {
        "hidden_dim": 1024,
        "num_layers": 3,
        "dropout": 0.1,

        "visual_projector": {
          "enabled": true,
          "type": "VisualKVPrefixProjector",
          "num_visual_prefix_tokens": 128,
          "compression_method": "cross_attention_resampler",
          "use_layerwise_projector": true,
          "use_kv_separate_projection": true
        },

        "text_projector": {
          "enabled": true,
          "type": "TextKVProjector",
          "alignment_strategy": "char_span_overlap",
          "fallback_alignment_strategy": "decode_reencode",
          "one_to_many_strategy": "weighted_pooling",
          "fusion_type": "residual",
          "use_layer_gate": true,
          "use_dynamic_weighting": true,
          "use_layerwise_projector": true
        },

        "final_cache": {
          "concat_order": [
            "visual_prefix_kv",
            "text_fused_kv"
          ],
          "concat_dim": "sequence",
          "use_as_qwen_past_key_values": true
        }
      }
    }
  },

  "training": {
    "learning_rate": 0.00001,
    "weight_decay": 0.003,
    "num_epochs": 1,
    "max_length": 768,
    "device": "cuda",
    "scheduler_type": "linear",
    "warmup_ratio": 0.1,
    "max_grad_norm": 1,
    "gradient_accumulation_steps": 64,
    "per_device_train_batch_size": 3,
    "num_processes": 1,

    "freeze": [
      "teacher",
      "base"
    ],

    "trainable_modules": [
      "projector.visual_projector",
      "projector.text_projector"
    ],

    "gradient_checkpointing": true,
    "empty_cache_interval": 50,
    "seed": 42
  },

  "output": {
    "output_dir": "checkpoints/deepseek_ocr2_to_qwen25_14b_dual_projector",
    "save_steps": 500,
    "eval_steps": 100,
    "wandb_config": {
      "project": "C2C",
      "mode": "offline",
      "entity": "shengkai866",
      "run_name": "deepseek_ocr2_to_qwen25_14b_dual_projector"
    }
  },

  "data": {
    "type": "DeepSeekOCR2QwenVLDataset",
    "kwargs": {
      "split": "train",
      "max_word_count": 1024,
      "num_samples": 500000,
      "include_image": true,
      "include_prompt": true,
      "include_response": true
    },
    "train_ratio": 0.99
  }
}
```

字段名称可以根据当前项目实际代码风格微调，但必须支持以下功能：

```text
1. 加载 DeepSeek-OCR2 作为 teacher / sharer / source
2. 加载 Qwen2.5-14B 作为 base / receiver / target
3. 配置 visual projector
4. 配置 text projector
5. 配置 visual prefix token 数量
6. 配置 text token alignment 方法
7. 配置 layer mapping 方法
8. 配置 final KV-cache 拼接顺序
9. 冻结两个大模型，只训练 projector
```

---

## 4. 整体训练目标

训练输入：

```text
image + user_prompt + target_response
```

训练目标：

```text
使用 DeepSeek-OCR2 提供 image + prompt 的 visual/text KV-cache。
使用 Qwen2.5-14B 作为最终生成模型。
训练两个 projector，使 Qwen 能够利用 DeepSeek-OCR2 的 cache 信息生成正确 response。
```

损失函数：

```text
loss = - sum log p_qwen(y_t | final_KV_cache, y_<t)
```

其中：

```text
final_KV_cache = [visual_prefix_kv ; text_fused_kv]
```

loss 只计算 target response 部分，不在 visual prefix 或 user prompt 上计算 loss。

---

## 5. 完整训练流程总览

完整训练流程如下：

```text
Step 1. 读取一条训练样本
        输入包括:
        - image
        - user_prompt
        - target_response

Step 2. DeepSeek-OCR2 forward / prefill
        输入:
        - image
        - user_prompt

        提取:
        - visual causal-flow token 对应的 KV-cache
        - user_prompt text token 对应的 KV-cache
        - DeepSeek-OCR2 text tokenization 信息

Step 3. Qwen2.5-14B forward / prefill
        输入:
        - user_prompt

        提取:
        - Qwen text prompt KV-cache
        - Qwen text tokenization 信息

Step 4. Visual Projector
        输入:
        - DeepSeek-OCR2 visual KV-cache

        输出:
        - Qwen-compatible visual prefix KV-cache

Step 5. Text Token Alignment
        对齐:
        - DeepSeek-OCR2 text tokens
        - Qwen text tokens

Step 6. Text Projector
        输入:
        - Qwen text KV-cache
        - aligned DeepSeek-OCR2 text KV-cache

        输出:
        - Qwen-compatible text fused KV-cache

Step 7. Final KV-cache 拼接
        final_K = concat([K_visual_prefix, K_text_fused], dim=sequence)
        final_V = concat([V_visual_prefix, V_text_fused], dim=sequence)

Step 8. Qwen2.5-14B response training
        使用 final_KV_cache 作为 Qwen 的 past_key_values。
        使用 target_response tokens 做 teacher-forcing。
        计算 next-token prediction loss。

Step 9. Backprop
        loss 只更新:
        - Visual Projector
        - Text Projector
        - gates
        - dynamic weights
        - resampler parameters

        不更新:
        - DeepSeek-OCR2
        - Qwen2.5-14B
```

---

## 6. Visual Projector 设置

### 6.1 Visual Projector 的目的

Visual Projector 的作用是将 DeepSeek-OCR2 的 visual causal-flow KV-cache 转换成 Qwen2.5-14B 可以直接使用的 visual prefix KV-cache。

DeepSeek-OCR2 能从图像中得到 visual causal-flow tokens，这些 tokens 表示：

```text
1. OCR 文本内容
2. 文档 layout
3. reading order
4. table structure
5. formula structure
6. image-region semantic information
```

这些 visual tokens 不对应 Qwen tokenizer 里的真实 token，因此不能和 Qwen text tokens 做一一对齐。

正确做法是：

```text
DeepSeek-OCR2 visual tokens
    -> Visual Projector / Resampler
    -> Qwen visual prefix KV-cache
```

也就是把视觉信息作为 Qwen 的额外 prefix memory。

---

### 6.2 Visual Projector 输入

DeepSeek-OCR2 输入：

```text
image + user_prompt
```

DeepSeek-OCR2 内部产生 visual causal-flow tokens。记 visual token 数量为：

```text
M = DeepSeek-OCR2 visual causal-flow token 数量
```

DeepSeek-OCR2 中通常：

```text
M = k * 144 + 256
```

其中：

```text
256 = global view tokens
144 = each local crop tokens
k   = number of local crops
```

所以：

```text
M ∈ [256, 1120]
```

Visual Projector 要提取 DeepSeek-OCR2 visual causal-flow tokens 对应的 KV-cache：

```text
K_source_visual, V_source_visual
```

抽象 shape：

```text
K_source_visual, V_source_visual:
[num_layers_source, batch_size, num_kv_heads_source, M, head_dim_source]
```

具体维度顺序以当前项目和 HuggingFace 输出为准。

---

### 6.3 Visual Projector 输出

Visual Projector 输出必须完全兼容 Qwen2.5-14B 的 KV-cache 格式。

配置中：

```json
"num_visual_prefix_tokens": 128
```

记：

```text
P = num_visual_prefix_tokens
```

Visual Projector 输出：

```text
K_visual_prefix, V_visual_prefix:
[num_layers_qwen, batch_size, num_kv_heads_qwen, P, head_dim_qwen]
```

也就是说，Visual Projector 需要完成：

```text
DeepSeek-OCR2 visual KV-cache
[M, source_num_kv_heads, source_head_dim]

        ↓

Visual Projector

        ↓

Qwen2.5-14B visual prefix KV-cache
[P, qwen_num_kv_heads, qwen_head_dim]
```

这里：

```text
M = source visual token length
P = target visual prefix token length
```

通常：

```text
M = 256 ~ 1120
P = 64 / 128 / 256
```

---

### 6.4 Visual Projector 推荐实现

建议实现类：

```python
class VisualKVPrefixProjector(nn.Module):
    """
    Project DeepSeek-OCR2 visual causal-flow KV-cache
    into Qwen2.5-14B visual prefix KV-cache.
    """
```

内部推荐包含：

```text
1. layer mapping
2. source KV reshape / flatten
3. cross-attention resampler
4. K projection
5. V projection
6. output reshape to Qwen past_key_values format
```

推荐使用 learnable query resampler：

```text
learnable_visual_queries: [P, hidden_dim]
```

这些 learnable queries cross-attend 到 DeepSeek-OCR2 的 M 个 visual KV states，然后输出 P 个 visual prefix states。

如果直接处理 KV-cache，推荐分别处理 K 和 V：

```text
K_visual_prefix = VisualKProjector(K_source_visual)
V_visual_prefix = VisualVProjector(V_source_visual)
```

如果处理 hidden states，则：

```text
H_visual_prefix = VisualResampler(H_source_visual)
K_visual_prefix = W_k(H_visual_prefix)
V_visual_prefix = W_v(H_visual_prefix)
```

本项目是 C2C / KV-cache projector，因此优先实现直接从 source KV-cache 到 target KV-cache 的 projector。

---

## 7. Text Projector 设置

### 7.1 Text Projector 的目的

Text Projector 的作用是复用当前项目 text-to-text C2C 的逻辑，对 DeepSeek-OCR2 和 Qwen2.5-14B 的文本 prompt KV-cache 做对齐和融合。

DeepSeek-OCR2 和 Qwen2.5-14B 都会看到用户问题文本：

```text
user_prompt
```

但是两者 tokenizer 不一定相同，所以 text token sequence 可能不同。

例如：

```text
Qwen tokens:
[图片中, 表格, 的, 总金额, 是, 多少, ？]

DeepSeek-OCR2 text tokens:
[图片, 中, 表格, 的, 总, 金额, 是多少, ？]
```

因此需要先做 token alignment。

---

### 7.2 Text Token Alignment

推荐默认使用：

```text
char_span_overlap
```

流程如下：

```text
1. 保留原始 user_prompt 字符串。
2. 用 Qwen tokenizer 得到 Qwen text tokens。
3. 用 DeepSeek-OCR2 tokenizer 得到 source text tokens。
4. 对每个 token 记录它在原始 user_prompt 中的 character span。
5. 对每个 Qwen token，找到与它 char span 有重叠的 DeepSeek-OCR2 tokens。
6. 根据 overlap length 计算权重。
7. 对 DeepSeek-OCR2 text KV-cache 做 weighted pooling。
8. 得到和 Qwen text tokens 等长的 aligned source text KV-cache。
```

形式上：

```text
Qwen token q_i   -> char span [a_i, b_i]
Source token s_j -> char span [c_j, d_j]

overlap_weight(i, j)
= length(intersection([a_i, b_i], [c_j, d_j])) / length([a_i, b_i])
```

然后：

```text
K_source_text_aligned[i]
= sum_j overlap_weight(i, j) * K_source_text[j]

V_source_text_aligned[i]
= sum_j overlap_weight(i, j) * V_source_text[j]
```

输出：

```text
K_source_text_aligned, V_source_text_aligned:
[num_layers_source, batch_size, num_kv_heads_source, T, head_dim_source]
```

其中：

```text
T = Qwen text prompt token 数量
```

如果 `char_span_overlap` 失败，则 fallback 到当前项目已有 alignment 方法，例如：

```text
first
```

或者：

```text
decode_reencode
```

`decode_reencode` 逻辑为：

```text
Qwen token -> decode string -> DeepSeek-OCR2 tokenizer re-encode
```

如果出现 one-to-many，不要只取一个 token，优先做 pooling。

---

### 7.3 Text Projector 输入

Text Projector 输入包括：

```text
1. Qwen text KV-cache
2. aligned DeepSeek-OCR2 text KV-cache
```

Qwen text KV-cache：

```text
K_qwen_text, V_qwen_text:
[num_layers_qwen, batch_size, num_kv_heads_qwen, T, head_dim_qwen]
```

Aligned DeepSeek-OCR2 text KV-cache：

```text
K_source_text_aligned, V_source_text_aligned:
[num_layers_source, batch_size, num_kv_heads_source, T, head_dim_source]
```

注意：经过 alignment 之后，source text KV 的 sequence length 应该和 Qwen text KV 的 sequence length 一致，都是 T。

---

### 7.4 Text Projector 输出

Text Projector 输出：

```text
K_text_fused, V_text_fused:
[num_layers_qwen, batch_size, num_kv_heads_qwen, T, head_dim_qwen]
```

输出 shape 必须和 Qwen text KV-cache 完全一致。

推荐 residual fusion：

```text
K_text_fused = K_qwen_text + gate * delta_K
V_text_fused = V_qwen_text + gate * delta_V
```

其中：

```text
delta_K, delta_V = TextProjector(
    K_qwen_text,
    V_qwen_text,
    K_source_text_aligned,
    V_source_text_aligned
)
```

这样可以避免直接覆盖 Qwen2.5-14B 原本的 text KV-cache。

如果当前项目已有以下模块，请尽量复用：

```text
projection
feature fusion
dynamic weighting
learnable gate
AllInOneProjector
```

---

## 8. Layer Mapping 设置

DeepSeek-OCR2 和 Qwen2.5-14B 的层数可能不同。请复用当前项目已有的：

```json
"mapping": "last_aligned"
```

含义是 terminal alignment：

```text
Qwen last layer         ↔ DeepSeek-OCR2 last layer
Qwen second last layer  ↔ DeepSeek-OCR2 second last layer
Qwen third last layer   ↔ DeepSeek-OCR2 third last layer
...
```

如果两边层数不同，从最后一层开始反向对齐，直到较浅模型的第一层。

需要实现或复用函数：

```python
def build_last_aligned_mapping(num_target_layers, num_source_layers):
    """
    Return mapping:
        target_layer_idx -> source_layer_idx
    """
```

Visual Projector 和 Text Projector 都应使用同一个 layer mapping，除非配置文件中单独覆盖。

---

## 9. Final KV-cache 拼接逻辑

Visual Projector 输出：

```text
K_visual_prefix, V_visual_prefix:
[num_layers_qwen, batch_size, num_kv_heads_qwen, P, head_dim_qwen]
```

Text Projector 输出：

```text
K_text_fused, V_text_fused:
[num_layers_qwen, batch_size, num_kv_heads_qwen, T, head_dim_qwen]
```

最终 Qwen 使用的 KV-cache 为：

```text
K_final = concat([K_visual_prefix, K_text_fused], dim=sequence)
V_final = concat([V_visual_prefix, V_text_fused], dim=sequence)
```

拼接后：

```text
K_final, V_final:
[num_layers_qwen, batch_size, num_kv_heads_qwen, P + T, head_dim_qwen]
```

拼接顺序必须是：

```text
[visual prefix KV ; text fused KV]
```

语义上等价于：

```text
[DeepSeek-OCR2 visual memory] + [user prompt text memory]
```

注意：

```text
visual prefix 不是 Qwen tokenizer 中的真实 token id。
visual prefix 是直接注入到 Qwen past_key_values 里的 KV-cache。
```

---

## 10. 使用 Final KV-cache 训练 Qwen Response

在得到：

```text
final_past_key_values = [visual_prefix_kv ; text_fused_kv]
```

之后，用 Qwen2.5-14B 继续在 response tokens 上做 teacher-forcing training。

训练输入：

```text
past_key_values = final_past_key_values
input_ids = target_response tokens shifted right
labels = target_response tokens
```

训练 loss：

```text
loss = cross_entropy(qwen_logits, target_response_labels)
```

注意：

```text
1. loss 只计算 target_response 部分。
2. 不要在 visual prefix 上计算 loss，因为 visual prefix 没有真实 token id。
3. 不要在 user prompt 上计算 loss，因为 user prompt 是 conditioning context。
```

---

## 11. Backprop 范围

训练时必须冻结：

```text
DeepSeek-OCR2
Qwen2.5-14B
```

只更新：

```text
Visual Projector
Text Projector
resampler parameters
layer gates
dynamic weighting modules
```

请确保代码中设置：

```python
for p in deepseek_ocr2.parameters():
    p.requires_grad = False

for p in qwen.parameters():
    p.requires_grad = False

for p in dual_projector.parameters():
    p.requires_grad = True
```

同时需要保证：

```text
即使 Qwen 和 DeepSeek-OCR2 被 freeze，projector 的输出仍然能够参与 Qwen response loss 的反向传播。
```

也就是说：

```text
projector output -> Qwen forward with past_key_values -> logits -> loss
```

这条计算图必须保留。

---

## 12. 推理流程

推理时与训练流程基本一致，但不计算 loss。

```text
Step 1. 输入 image + user_prompt

Step 2. DeepSeek-OCR2 prefill
        提取:
        - visual causal-flow KV-cache
        - text prompt KV-cache

Step 3. Qwen2.5-14B prefill
        提取:
        - Qwen text prompt KV-cache

Step 4. Visual Projector
        DeepSeek-OCR2 visual KV
            -> Qwen visual prefix KV

Step 5. Text Alignment + Text Projector
        DeepSeek-OCR2 text KV + Qwen text KV
            -> Qwen text fused KV

Step 6. 拼接 final KV-cache
        final_KV = [visual_prefix_KV ; text_fused_KV]

Step 7. Qwen2.5-14B decode
        past_key_values = final_KV
        generate final response
```

---

## 13. MVP 实现优先级

如果完整双 projector 一次性实现太复杂，请先实现 MVP。

### 13.1 MVP：只实现 Visual Projector

禁用 Text Projector：

```json
"text_projector": {
  "enabled": false
}
```

MVP 训练流程：

```text
1. DeepSeek-OCR2 提取 visual causal-flow KV-cache
2. Qwen2.5-14B 提取 user prompt text KV-cache
3. Visual Projector 将 OCR2 visual KV 映射为 Qwen visual prefix KV
4. 拼接:
   K_final = [K_visual_prefix ; K_qwen_text]
   V_final = [V_visual_prefix ; V_qwen_text]
5. Qwen 使用 final KV-cache 在 response 上计算 loss
6. 只训练 Visual Projector
```

MVP 不需要做 text alignment。

### 13.2 Full Version：加入 Text Projector

完整版本：

```text
1. DeepSeek-OCR2 visual KV
      -> Visual Projector
      -> Qwen visual prefix KV

2. DeepSeek-OCR2 text KV + Qwen text KV
      -> Text Alignment
      -> Text Projector
      -> Qwen text fused KV

3. Final KV
      = [visual prefix KV ; text fused KV]

4. Qwen decode / train response
```

---

## 14. 建议新增或修改的代码模块

请尽量遵循当前项目代码风格。

建议新增：

```text
projectors/deepseek_ocr2_qwen25_dual_projector.py
```

包含：

```python
class DeepSeekOCR2ToQwen25DualProjector(nn.Module):
    """
    Main wrapper that contains:
    1. visual_projector
    2. text_projector

    It receives source DeepSeek-OCR2 caches and target Qwen caches,
    then returns final Qwen-compatible past_key_values.
    """

class VisualKVPrefixProjector(nn.Module):
    """
    Project DeepSeek-OCR2 visual causal-flow KV-cache
    into Qwen2.5-14B visual prefix KV-cache.
    """

class TextKVProjector(nn.Module):
    """
    Align DeepSeek-OCR2 text tokens with Qwen text tokens,
    then fuse source text KV-cache into Qwen text KV-cache.
    """
```

建议新增：

```text
utils/token_alignment.py
```

包含：

```python
def build_char_span_alignment(...):
    """
    Build alignment from Qwen text tokens to DeepSeek-OCR2 text tokens
    using character span overlap.
    """

def build_decode_reencode_alignment(...):
    """
    Fallback token alignment method.
    """

def pool_aligned_kv(...):
    """
    Pool source KV-cache according to token alignment weights.
    """
```

建议新增：

```text
utils/layer_mapping.py
```

包含：

```python
def build_last_aligned_mapping(num_target_layers, num_source_layers):
    """
    Build terminal layer alignment:
    target last layer -> source last layer.
    """
```

如果当前项目已经有类似文件或函数，请优先复用当前实现，而不是重复造轮子。

---

## 15. Shape Validation

请在代码中加入明确的 assert / validation，确保所有 projector 输出都和 Qwen2.5-14B 的 KV-cache 格式一致。

至少检查：

```text
K_visual_prefix sequence length == P
V_visual_prefix sequence length == P

K_text_fused sequence length == T
V_text_fused sequence length == T

K_final sequence length == P + T
V_final sequence length == P + T

num_kv_heads == qwen_num_kv_heads
head_dim == qwen_head_dim
num_layers == qwen_num_layers
```

如果当前项目使用 HuggingFace Qwen 格式，通常每层 past_key_values 为：

```text
K_l: [batch_size, num_kv_heads, seq_len, head_dim]
V_l: [batch_size, num_kv_heads, seq_len, head_dim]
```

请以实际 Qwen2.5-14B 输出格式为准。

---

## 16. 关键注意事项

### 16.1 Visual tokens 不做 text alignment

DeepSeek-OCR2 的 visual causal-flow tokens 不是 Qwen tokenizer 中的真实 tokens。  
它们没有对应的 Qwen text token id。

所以不要做：

```text
visual_token_i ↔ qwen_text_token_i
```

正确做法是：

```text
visual tokens
    -> visual projector / resampler
    -> Qwen visual prefix KV
```

### 16.2 Text tokens 才做 token alignment

只有用户文本 prompt 部分才做 token alignment：

```text
DeepSeek-OCR2 text tokens ↔ Qwen text tokens
```

alignment 后再做 text projector。

### 16.3 Projector output 必须和 Qwen KV-cache 完全一致

最终所有 projector 输出都必须是 Qwen2.5-14B 的 KV-cache 格式：

```text
[num_layers_qwen, batch_size, num_kv_heads_qwen, seq_len, head_dim_qwen]
```

或者项目实际使用的 HuggingFace `past_key_values` 格式。

### 16.4 Final KV-cache 的顺序必须固定

拼接顺序必须是：

```text
[visual prefix KV ; text fused KV]
```

不要反过来。

### 16.5 Loss 只算 response

不要对 prompt 或 visual prefix 算 loss。

训练时 Qwen 的条件上下文是：

```text
final_KV_cache
```

被预测的目标是：

```text
target_response
```

---

## 17. 最终代码应支持的能力

最终代码需要支持：

```text
1. 从 JSON 配置文件构造 DeepSeekOCR2ToQwen25DualProjector
2. 加载 DeepSeek-OCR2 作为 teacher/sharer/source
3. 加载 Qwen2.5-14B 作为 base/receiver/target
4. 冻结 DeepSeek-OCR2 和 Qwen2.5-14B
5. 提取 DeepSeek-OCR2 visual causal-flow KV-cache
6. 提取 DeepSeek-OCR2 text prompt KV-cache
7. 提取 Qwen2.5-14B text prompt KV-cache
8. Visual Projector 输出 Qwen visual prefix KV-cache
9. 对 DeepSeek-OCR2 text tokens 和 Qwen text tokens 做 alignment
10. Text Projector 输出 Qwen text fused KV-cache
11. 拼接 final KV-cache
12. 使用 final KV-cache 作为 Qwen past_key_values
13. 在 response 上计算 next-token prediction loss
14. 只更新两个 projector 的参数
15. 支持推理时用 final KV-cache 让 Qwen2.5-14B 生成最终答案
```

---

## 18. 最终一句话总结

本任务要实现的是：

```text
DeepSeek-OCR2 visual KV
    -> Visual Projector
    -> Qwen visual prefix KV

DeepSeek-OCR2 text KV + Qwen text KV
    -> Text Alignment
    -> Text Projector
    -> Qwen text fused KV

Final Qwen KV
    = [Qwen visual prefix KV ; Qwen text fused KV]

Qwen2.5-14B uses Final Qwen KV to predict target_response.
DeepSeek-OCR2 and Qwen2.5-14B are frozen.
Only the two projectors are trained.
```