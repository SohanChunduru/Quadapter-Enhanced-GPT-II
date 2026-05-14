# Quadapter-Enhanced GPT-2

> **CS224N Final Project — Stanford University**
> For this project, I implemented and optimized quantized GPT-2 models with Quadapter, reducing model size and compute while improving accuracy over standard quantized baselines and benchmarked baseline, quantized, and Quadapter-enhanced GPT-2 pipelines across multiple NLP tasks to evaluate performance and efficiency tradeoffs.

A PyTorch implementation of GPT-2 enhanced with **Quadapter** — a quantization-aware adapter layer that replaces standard LayerNorm + linear projections with quantized equivalents, enabling efficient fine-tuning with reduced precision overhead. **Quadapter** was implemented based on this paper: https://arxiv.org/abs/2211.16912

Built on top of GPT-2 for three NLP tasks: **sentiment classification**, **paraphrase detection**, and **Shakespearean sonnet generation**.

---

## Overview

This project extends a from-scratch GPT-2 implementation with a custom Quadapter module. The Quadapter replaces the feed-forward sub-layer's LayerNorm + first linear projection with a quantized variant (`QuadapterLayer_LayerNormPlusLinear`), using learnable per-channel scaling factors (`A`) and 8-bit dynamic quantization — all while preserving gradient flow via straight-through estimators.

### Key Components

| Module | Description |
|---|---|
| `models/gpt2.py` | Core GPT-2 model loaded from pretrained HuggingFace weights |
| `models/quadaptergpt2.py` | `QuadapterModel` — GPT-2 with Quadapter layers replacing standard GPT-2 layers |
| `modules/quadapter_layer.py` | `QuadapterLayer` and `Quantizer` — the core quantization-aware adapter |
| `modules/attention.py` | Causal self-attention |
| `modules/gpt2_layer.py` | Standard GPT-2 transformer layer |
| `classifier.py` | Sentiment classification on SST / CFIMDB |
| `paraphrase_detection.py` | Paraphrase detection on the Quora dataset |
| `sonnet_generation.py` | Fine-tuned sonnet generation |
| `optimizer.py` | Custom AdamW optimizer |
| `config.py` | `GPT2Config` and `PretrainedConfig` classes |

---

## Tasks

### 1. Sentiment Classification
Trains a `GPT2SentimentClassifier` on the **Stanford Sentiment Treebank (SST)** and **CFIMDB** datasets. Supports two fine-tuning modes:
- `last-linear-layer` — freeze GPT-2, only train the classification head
- `full-model` — end-to-end fine-tuning

### 2. Paraphrase Detection
Trains a `ParaphraseGPT` model on the **Quora Question Pairs** dataset using a cloze-style prompt:
> *Is "{s1}" a paraphrase of "{s2}"? Answer "yes" or "no":*

The model predicts over the next token and is trained with cross-entropy loss.

### 3. Sonnet Generation
Fine-tunes `SonnetGPT` on Shakespeare's sonnets with nucleus sampling (`top_p`) and temperature-controlled generation.

---

## Setup

### Requirements
- Python 3.8
- PyTorch
- Transformers 4.46.3
- einops 0.8.0

### Install via Conda

```bash
conda env create -f env.yml
conda activate cs224n_dfp
```

Or manually:

```bash
pip install torch transformers==4.46.3 einops==0.8.0 tqdm scikit-learn sacrebleu
```

---

## Usage

### Sentiment Classification

```bash
# Train with last-linear-layer fine-tuning
python classifier.py --fine-tune-mode last-linear-layer --use_gpu

# Train with full model fine-tuning
python classifier.py --fine-tune-mode full-model --use_gpu --epochs 10 --lr 1e-5
```

### Paraphrase Detection

```bash
python paraphrase_detection.py --use_gpu --epochs 10 --lr 1e-4
```

To use the Quadapter model variant, see `paraphrase_detection_quadapter_training.py`.

### Sonnet Generation

```bash
python sonnet_generation.py --use_gpu
```

To use the Quadapter-enhanced variant, see `sonnet_generation_quadapter_training.py`.

---

## Key Arguments

| Argument | Default | Description |
|---|---|---|
| `--epochs` | 10 | Number of training epochs |
| `--lr` | 1e-3 | Learning rate |
| `--batch_size` | 8 | Batch size (SST: 64, CFIMDB: 8 for 12GB GPU) |
| `--hidden_dropout_prob` | 0.3 | Dropout probability |
| `--fine-tune-mode` | `last-linear-layer` | Fine-tuning strategy (classifier only) |
| `--model_size` | `gpt2` | GPT-2 variant: `gpt2`, `gpt2-medium`, `gpt2-large` |
| `--use_gpu` | False | Enable CUDA |

---

## Data

All datasets are pre-split and located in the `data/` directory:

| File | Task |
|---|---|
| `ids-sst-{train,dev,test-student}.csv` | SST sentiment |
| `ids-cfimdb-{train,dev,test-student}.csv` | CFIMDB sentiment |
| `quora-{train,dev,test-student}.csv` | Paraphrase detection |
| `sonnets.txt` | Shakespeare sonnets (training) |
| `sonnets_held_out.txt` | Held-out sonnets (evaluation) |

---

## Predictions

Pre-generated predictions are stored in `predictions/`:

- `full-model-{sst,cfimdb}-{dev,test}-out.csv`
- `last-linear-layer-{sst,cfimdb}-{dev,test}-out.csv`
- `para-{dev,test}-output.csv`
- `generated_sonnets.txt`

---

## Quadapter Design

The Quadapter fuses a `LayerNorm` and a linear projection into a single quantization-aware module:

```
W1' = A * W1          (scaled LayerNorm weights)
x'  = Q1(W1') * x     (8-bit quantized multiply)
a   = Qa(x' + A*b1)   (quantized activation)
W2' = W2 * (1/A)      (inverse-scaled linear weights)
out = Q2(W2') @ a^T + b2
```

The scaling vector `A` (frozen by default) absorbs the per-channel normalization into the weight matrices, enabling integer-arithmetic-friendly inference without a separate quantization calibration step.

---

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.
