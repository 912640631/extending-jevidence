# Third-Party Dependencies, Upstream Credits, and Data Notices

This repository builds upon and extends two upstream open-source projects,
evaluates cross-backbone generalization on three additional external decision
models, and evaluates on several external datasets that are **not**
redistributed here.

## 1. Core Upstream Software

### Jevidence
- **Repository**: <https://github.com/andrewncheng/jevidence>
- **Pinned reference commit**: `3f06928`
- **License**: MIT License (Copyright (c) 2026 The Jevidence authors)
- **What we reuse / build upon**:
  - The core idea of training a lightweight linear probe on frozen full-attention features with leave-one-out (LOO) negative-Pearson supervision and dev-set `Q` selection.
  - The upstream two-block near-decision attention feature formulation (`[A_T | mean(A_{T-1..T-K})]`) and unit-level evaluation metrics (Hit@1, Recall@5, AUROC, Unit Pearson).
  - **Important difference from official Jeff models**: Our baseline `J3` reproduces Jevidence's two-block feature and negative-Pearson fitting procedure on the frozen **GS1-9B** backbone using a local 2,000-question LOO split (`loo_train_pearson`), rather than the official 44,747-question Gemma/Qwen Jeff checkpoints. Official `Jeff-1.1-Qwen-4B` numbers are cited separately for reference only.

### GS1 (System One Native Typed Decision Models)
- **Repository**: <https://github.com/bigai-nlco/GS1>
- **Pinned reference commit**: `5fd6036`
- **License**: Apache License 2.0 (Copyright BIGAI)
- **What we reuse / build upon**:
  - Frozen `GS1-9B` backbone, `xml_decision` prompt compiler, `branch_logits`, and `StateMapping` overlap-allocation geometry.
  - Our repository does **not** vendor GS1 or `transformers` source copies; install `gs1` from upstream and configure `ATTR_MODEL_DIR` to point to a local `GS1-9B` checkpoint.

## 2. External Backbones Evaluated in Cross-Backbone Validation (Table 4 & Table 5)

Neither upstream source code nor model checkpoints nor refitted probe weights
for the three validation backbones below are redistributed in this repository.
Only thin, path-agnostic reference adapters are provided under
[`examples/cross_backbone_adapters/`](examples/cross_backbone_adapters/). Users
reproducing Table 4 or Table 5 must obtain each upstream package and checkpoint
directly and comply with its respective license:

### karpo-decision (`karpo-decision-12B`)
- **Upstream**: MachinePulseAI / `karpo-decision` (<https://huggingface.co/MachinePulseAI/karpo-decision-12B>)
- **License**: Apache License 2.0
- **Role**: Cross-family (Gemma 4 12B, 40 sliding + 8 bidirectional full layers) validation backbone in Table 4.

### StartLux-Decision (`StartLux-Decision-v1-9B`)
- **Upstream**: `startlux-models/StartLux-Decision-v1-9B` (<https://huggingface.co/startlux-models/StartLux-Decision-v1-9B>)
- **License**: **Creative Commons Attribution-NonCommercial 4.0 International (`CC-BY-NC-4.0`)**
- **Role**: Pure-causal attention validation backbone in Table 4 (research/non-commercial evaluation only).

### pplx-decider (`pplx-decider-flash-v1.3`)
- **Upstream**: Perplexity AI / `perplexity-ai/pplx-decider-flash-v1.3` (derived from `Qwen/Qwen3.5-4B`)
- **License**: Apache License 2.0 (check upstream Hugging Face access/authentication terms)
- **Role**: Cross-scale (Qwen3.5 4B, non-causal full attention) validation backbone in Table 4 and native `locate-span` paradigm comparison in Table 5.

## 3. External Datasets (Not Redistributed)

No raw or prepared document texts, per-question quoted excerpts, or model checkpoints are redistributed in this repository. External datasets have distinct licenses (including `restricted` and `unclear` subsets in upstream collections) and must be obtained directly from their original sources for local reproduction:

- **Jevidence Data**: <https://huggingface.co/datasets/jevidence-lab/jevidence-data>
- **ContractNLI**: <https://stanfordnlp.github.io/contract-nli/>
- **Evidence Inference 2.0**: <https://evidence-inference.ebm-nlp.com/download/>
- **ERASER (MultiRC)**: <https://www.eraserbenchmark.com/>

See [`docs/data_and_licensing.md`](docs/data_and_licensing.md) for local build instructions, deduplication rules, and split provenance.
