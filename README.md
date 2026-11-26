# Memora: Memory-Augmented Transformer Research

**Comparing a Vanilla Transformer, Titans neural memory, and Kronos continuous-thought training on language-modeling tasks.**

[![Python](https://img.shields.io/badge/Python-3.11-blue)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/Framework-PyTorch-orange)](https://pytorch.org/)
[![Dataset](https://img.shields.io/badge/Dataset-WikiText--2-informational)](https://huggingface.co/datasets/Salesforce/wikitext)
[![Status](https://img.shields.io/badge/Status-Experimental-yellow)](#limitations-and-next-steps)

## Overview

Memora is a PyTorch research and engineering project exploring how alternative transformer architectures process text, learn next-token predictions, and incorporate memory or continuous latent reasoning. It provides three selectable architectures, shared data-loading infrastructure, training and evaluation workflows, checkpointing, and visualization utilities.

The goal is to **implement and evaluate these architectures under a reproducible experimental setup**, rather than to claim that memory augmentation is inherently superior to a standard transformer.

### Architectures

| Architecture | Implementation | Key idea | Training approach |
|---|---|---|---|
| **Vanilla Transformer** | `src/models/transformer_arch/vanilla_transformer.py` | Standard transformer baseline | Next-token language modeling |
| **Titans** | `src/models/transformer_arch/titans_transformer.py`, `src/models/memory.py` | Neural-memory module integrated with attention; configurable segment processing | Next-token language modeling with memory enabled |
| **Kronos** | `src/models/transformer_arch/kronos_transformer.py` | Continuous-thought tokens and a modified reasoning-span pathway | Coconut-style training strategy on selected spans |

Kronos uses a different training objective from the standard next-token baseline. Comparisons involving Kronos should account for this distinction.

## Architecture and workflow

```mermaid
flowchart TD
    A[WikiText-2 raw text] --> B[Tokenizer and sequence chunking]
    B --> C[DataLoader and padding mask]
    C --> D{Model selection}
    D --> E[Vanilla Transformer]
    D --> F[Titans + neural memory]
    D --> G[Kronos + continuous-thought pathway]
    E --> H[Trainer / optimization]
    F --> H
    G --> I[Coconut training strategy]
    H --> J[Checkpoints and logs]
    I --> J
    J --> K[Validation and training plots]
```

The evaluator calculates masked, token-weighted next-token cross-entropy, perplexity (`exp(loss)`), and next-token accuracy. Titans requires internal gradient computation during its memory forward pass, even during validation; evaluation therefore handles the memory architecture differently from an ordinary `no_grad` forward pass.

## Features implemented

- Three selectable model architectures (`vanilla`, `titans`, `kronos`).
- Configurable model dimension, transformer depth, attention heads, sequence length, and batch size.
- Neural-memory integration and memory-gradient diagnostic checks for Titans.
- WikiText-2 data download, tokenization, sequence batching, and ignored padding labels (`-100`).
- CUDA-enabled training, model checkpointing, and training metrics visualization.
- Validation loss, perplexity, next-token accuracy, and evaluated-token counts.
- Additional comparison, attention visualization, and long-context evaluation scripts in the repository.

## Project structure

```text
Memora-Memory-Augmented-Transformer/
├── main.py
├── download_wikitext.py
├── requirements.txt
├── benchmark_results.md
├── src/
│   ├── config.py
│   ├── data/
│   ├── models/
│   │   ├── memory.py
│   │   └── transformer_arch/
│   │       ├── vanilla_transformer.py
│   │       ├── titans_transformer.py
│   │       └── kronos_transformer.py
│   ├── training/
│   │   ├── trainer.py
│   │   └── metrics.py
│   ├── evaluation/
│   └── visualizations/
├── results/
│   ├── vanilla_training.png
│   ├── titans_training.png
│   └── kronos_training.png
├── test_loss.py
└── test_wikitext.py
```

`data/`, `outputs/`, local virtual environments, and large checkpoint files are intentionally excluded from version control. The `results/` directory contains selected plots intended for the repository.

## Setup (Windows PowerShell)

### 1. Clone and create a virtual environment

```powershell
git clone https://github.com/shaikashraf07/Memora-Memory-Augmented-Transformer.git
cd Memora-Memory-Augmented-Transformer
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Use Python 3.11 for the environment used during the experiments.

### 2. Install dependencies

Install a suitable PyTorch build for your CPU or NVIDIA CUDA setup, following the [official PyTorch installation instructions](https://pytorch.org/get-started/locally/), then install the project dependencies:

```powershell
python -m pip install -r requirements.txt
```

Check the active interpreter and device:

```powershell
python -c "import sys, torch; print(sys.executable); print(torch.__version__); print('CUDA available:', torch.cuda.is_available())"
```

The initial experiments were run with Python 3.11.9 and CUDA-enabled PyTorch on an NVIDIA RTX 3050 Laptop GPU (6 GB VRAM).

### 3. Download WikiText-2

```powershell
python download_wikitext.py
```

The script downloads `Salesforce/wikitext` (`wikitext-2-raw-v1`) into:

```text
data/wikitext2/wiki.train.tokens
data/wikitext2/wiki.valid.tokens
data/wikitext2/wiki.test.tokens
```

The default tokenizer used in these experiments is `bert-base-uncased`. Perplexity is tokenizer-dependent, so results should be compared only under matching tokenization and evaluation conventions.

## Reproduce the initial WikiText-2 experiments

These examples use a small configuration selected for functional verification on a 6 GB laptop GPU: **model dimension 64, depth 1, context length 64, batch size 2**, with **30 training steps**. These are smoke experiments, not converged-model benchmarks.

### Vanilla Transformer

```powershell
python main.py --mode train --model_type vanilla --dataset wikitext --wikitext_version 2 --data_path .\data\wikitext2 --model_dim 64 --depth 1 --heads 8 --seq_length 64 --val_seq_length 64 --batch_size 2 --val_batch_size 2 --max_steps 30 --max_epochs 5 --warmup_steps 5 --eval_every 30 --save_every 30 --output_dir .\outputs\wikitext_vanilla_30
```

### Titans with neural memory

```powershell
python main.py --mode train --model_type titans --use_memory --dataset wikitext --wikitext_version 2 --data_path .\data\wikitext2 --model_dim 64 --depth 1 --heads 2 --dim_head 32 --segment_len 64 --seq_length 64 --val_seq_length 64 --batch_size 2 --val_batch_size 2 --max_steps 30 --max_epochs 5 --warmup_steps 5 --eval_every 30 --save_every 30 --output_dir .\outputs\wikitext_titans_30
```

### Kronos continuous-thought model

```powershell
python main.py --mode train --model_type kronos --dataset wikitext --wikitext_version 2 --data_path .\data\wikitext2 --model_dim 64 --depth 1 --heads 2 --dim_head 32 --seq_length 64 --val_seq_length 64 --batch_size 2 --val_batch_size 2 --max_steps 30 --max_epochs 5 --warmup_steps 5 --eval_every 30 --save_every 30 --output_dir .\outputs\wikitext_kronos_30
```

Training produces checkpoints and `training_metrics.png` under each output directory. The project may perform more than one full validation pass at the end of training; this is a known efficiency improvement opportunity.

## Preliminary experimental results

The table below reports **short, three-step pipeline-verification experiments**, not fair or converged performance benchmarks. Results are shown to establish that training and evaluation executed end to end.

| Architecture | Training steps | Validation loss | Validation perplexity | Next-token accuracy | Evaluated tokens |
|---|---:|---:|---:|---:|---:|
| Vanilla Transformer | 3-step evaluation tested | Not recorded here | Not recorded here | Not recorded here | — |
| Titans + neural memory | 3 | **10.2884** | **29,389.05** | **0.0230%** | 234,927 |
| Kronos | 3 | **10.2969** | **29,639.36** | **0.0085%** | 234,927 |

**Interpretation:** The models were initialized with small configurations and trained for too few steps to learn meaningful language-modeling distributions. High perplexity and low accuracy are expected at this stage. The numerical difference between Titans and Kronos **does not demonstrate an architectural advantage**. Random initialization, differing training objectives, and lack of repeated seeded runs prevent causal conclusions.

The Kronos three-step validation values above were collected before the subsequent training-bookkeeping correction. A fresh, consistently configured run is required for publishable comparisons. The actual 30-step validation figures have not been independently recorded in this table.

### Titans neural-memory gradient check

A targeted training diagnostic found **18 parameters categorized as memory parameters**, and displayed nonzero gradient magnitudes for memory components including `to_query`, `to_out`, and layers of the memory MLP. This verifies gradient propagation through sampled memory components during training; it **does not** establish a memory-related performance gain or correct cross-batch persistence.

## Training visualizations

The following plots were generated during the 30-step WikiText-2 experiments and copied into `results/`.

### Vanilla Transformer

![Vanilla Transformer training metrics](results/vanilla_training.png)

### Titans with neural memory

![Titans training metrics](results/titans_training.png)

### Kronos

![Kronos training metrics](results/kronos_training.png)

*Plots illustrate training behavior and diagnostic execution. They should not be interpreted as statistically significant comparisons without controlled reruns.*

## Validation and reproducibility notes

- Language modeling uses next-token targets, with padding labels masked by `-100`.
- Reported validation loss is averaged over valid target tokens; perplexity is calculated from that aggregate loss.
- Validation loss for conventional perplexity is calculated without label smoothing.
- A common sequence length, tokenizer, dataset split, and evaluation protocol are required for meaningful comparisons.
- Kronos' Coconut-style objective operates on modified reasoning spans. Its training metrics and standard next-token validation metrics represent different tasks unless target alignment and objective equivalence are verified.
- The code includes separate model comparison and needle-in-a-haystack utilities, but results from those evaluations are **not claimed** here.

## Limitations and next steps

1. **Longer controlled training:** compare equally sized or parameter-matched models for a fixed optimizer-update and token budget, with multiple seeds.
2. **Kronos target alignment:** verify the semantic mapping between continuous-thought positions and original suffix tokens, not only tensor shapes.
3. **Memory ablations:** compare Titans with and without neural memory, and measure long-context retrieval rather than relying on short-sequence perplexity alone.
4. **Efficiency profiling:** collect training throughput, peak CUDA memory, and inference latency.
5. **Evaluation efficiency:** avoid redundant full-validation passes and document exact environment versions.

## Tech stack

Python · PyTorch · Hugging Face Transformers and Datasets · Einops · NumPy · Matplotlib · CUDA · Git/GitHub

## Repository

[Memora-Memory-Augmented-Transformer](https://github.com/shaikashraf07/Memora-Memory-Augmented-Transformer)

This repository documents an experimental implementation and its preliminary verification results. It is not presented as a production-ready language model.
