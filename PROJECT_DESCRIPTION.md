# Reading Through Another Model's Memory: Cross-Model KV-Cache Transfer for Document QA

*Ongoing research project · PyTorch, Hugging Face Transformers, multi-GPU SLURM training*

## Short version (for a project card)

Can a text-only LLM answer questions about a document image without ever seeing the image, by reading the KV cache of a vision model that did? I built a cache-to-cache pipeline that projects the attention cache of DeepSeek-OCR2 (a 3B vision OCR model) into Qwen2.5-14B, with both models frozen and only a learned projector in between. Careful ablations show the receiver picks up *what kind of document* it is looking at, but not *what the document says*. That result points to a concrete limit of cross-model cache transfer when the two models do not share the same tokens.

## Full version

**Motivation.** Cache-to-Cache (C2C) communication lets one LLM pass its internal state to another through their KV caches instead of through generated text. It works well between text models that read the same input, because each source token has a matching target token and the projector only has to *correct* the receiver's own cache. I asked whether the same idea extends across modalities: can a vision model's cache give a text-only LLM the ability to read documents?

**Setup.** DeepSeek-OCR2 (sender) encodes a page into ~1,100 visual tokens. A trainable dual projector turns its cache into input for Qwen2.5-14B (receiver):
- a **visual projector** maps the sender's per-layer KV at image positions into a *visual prefix* in each of Qwen's 48 layers, with rotary position encoding applied so the prefix behaves like real preceding tokens;
- a **text projector** fuses the sender's KV for the question into Qwen's own question KV (C2C-style residual fusion over tokenizer-aligned positions).

Both LLMs stay frozen. Training and evaluation use single-page DocVQA (~39k training questions over ~10k pages; 5.3k validation questions).

**What I built**
- A training and evaluation stack for injecting variable-length, position-encoded KV prefixes into a frozen 14B model, split across two GPUs.
- A diagnostic protocol that measures whether the model *uses the image* rather than only whether it answers correctly: swapping in another page's image, removing the visual prefix, or removing text fusion, all compared per sample; plus an overfitting test on "ambiguous" questions (e.g. "What is the date?") that cannot be answered from the question text alone.
- An OCR-pretraining stage: DeepSeek-OCR2 transcriptions of 11.5k pages, used as dense labels to teach the projector to make Qwen reproduce the page text before it learns to answer questions.
- A shared-trunk projector that cuts the visual projector from 630M to 112M parameters.

**Findings**
- *Compression was the first bottleneck.* Pooling the ~1,100 visual tokens into 128 learned slots left the model almost blind: swapping the image changed validation loss by only 0.17 nats. Keeping every visual token, followed by OCR pretraining, raised this image dependence to 0.45 nats and improved ANLS from 0.076 to 0.102.
- *The frozen receiver learns gist, not text.* The model can memorize image–answer pairs (90% exact match with the right image vs. 6% with a swapped one on held-in data), and its page transcriptions match the document's genre and topic. But they are mostly invented text: with the right image, transcription loss is only 0.08 nats/token lower than with a wrong one. Absolute DocVQA accuracy therefore stays low.
- *Why, as a hypothesis.* C2C works as a residual correction to KV entries the receiver already produced for the same tokens. A visual prefix has no such counterpart, so the projector has to synthesize KV entries that the frozen receiver can read character by character. The experiments suggest a frozen receiver can extract coarse semantics from such entries but not verbatim content.
- *Debugging lesson.* An early evaluation bug made the model look far worse than it was: the teacher-forcing pass silently appended the gold answer to the shared Hugging Face cache before greedy decoding. Separating the two caches fixed it, and every result above uses the corrected evaluation.

**Status and next steps.** I am currently testing whether longer OCR pretraining changes the picture, by tracking image dependence across checkpoints. The next directions are lightweight adaptation of the receiver's attention (LoRA), or using the OCR transcription itself as the shared medium so that cache fusion again operates on aligned tokens.
