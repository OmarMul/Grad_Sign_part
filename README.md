# GFSLT-VLP: Gloss-Free Sign Language Translation with Visual-Language Pretraining

<p align="center">
  <img src="image.png" alt="GFSLT-VLP Architecture Overview" width="900"/>
</p>

<p align="center">
  <b>Improving Gloss-Free Sign Language Translation via Visual-Language Pre-training and Text-to-Sign Keypoint Generation</b>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2307.14768"><img src="https://img.shields.io/badge/arXiv-2307.14768-b31b1b.svg" alt="arXiv"></a>
  <a href="https://github.com/zhoubenjia/GFSLT-VLP"><img src="https://img.shields.io/badge/Upstream-GFSLT--VLP-blue" alt="Upstream Repo"></a>
  <img src="https://img.shields.io/badge/Python-3.8+-3776AB.svg?logo=python&logoColor=white" alt="Python 3.8+">
  <img src="https://img.shields.io/badge/PyTorch-1.11+-EE4C2C.svg?logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/License-MIT-green.svg" alt="License">
</p>

---

## 📄 Paper

> **Gloss-free Sign Language Translation: Improving from Visual-Language Pretraining**
>
> Benjia Zhou, Zhigang Chen, Albert Clapés, Jun Wan, Yanyan Liang, Sergio Escalera, Zhen Lei, Du Zhang
>
> *arXiv preprint arXiv:2307.14768, 2023*

**TL;DR** — This work proposes a two-stage framework that **eliminates the need for gloss annotations** in Sign Language Translation (SLT). Stage 1 performs Visual-Language Pre-training (VLP) by combining CLIP-style contrastive learning with masked self-supervised learning to align sign video features with text representations. Stage 2 inherits the pre-trained Visual Encoder and Text Decoder into an end-to-end encoder-decoder model for direct sign video → spoken language translation. The method achieves **state-of-the-art gloss-free SLT** results, with **≥+5 BLEU-4** improvement on PHOENIX14T and **≥+3 BLEU-4** on CSL-Daily, even approaching gloss-based methods.

---

## ✨ Key Features

- **Gloss-Free Translation** — Directly translates sign language videos to spoken language text without intermediate gloss annotations
- **Visual-Language Pre-training (VLP)** — Novel two-objective pre-training: contrastive alignment (CLIP-style) + masked language model reconstruction
- **Parameter Inheritance** — Pre-trained Visual Encoder and Text Decoder weights seamlessly transfer to the downstream SLT model
- **Strong Data Augmentation** — Aggressive video augmentation strategies to address the data-hungry nature of VLP
- **Text-to-Sign Keypoint Generation** *(Extended)* — An additional pipeline for generating sign language keypoint sequences from text, using Graph Neural Networks (GATv2), Spatial-Temporal 3D CNNs, and an autoregressive Transformer decoder

---

## 🏗️ Architecture Overview

The system is built around a **two-stage training pipeline**:

### Stage 1: Visual-Language Pre-training (VLP)
> Script: [`train_vlp_v2.py`](train_vlp_v2.py)

Two complementary pre-training objectives are trained simultaneously:

| Objective | Module | Loss | Purpose |
|-----------|--------|------|---------|
| **Contrastive Alignment** | `SLRCLIP` (ImageCLIP + TextCLIP) | Symmetric KL-divergence (𝓛_s) | Align sign video & text embeddings in a shared space |
| **Masked Reconstruction** | `Text_Decoder` | Cross-entropy (𝓛_c) | Reconstruct masked sentences to learn syntactic/semantic properties |

### Stage 2: Gloss-Free Sign Language Translation (GFSLT)
> Script: [`train_slt.py`](train_slt.py)

An end-to-end encoder-decoder model (`gloss_free_model`) inherits pre-trained weights and is fine-tuned with cross-entropy loss (𝓛_g) for direct video → text translation:

```
Sign Video → [ResNet18 + TemporalConv] → [MBart Encoder] → [MBart Decoder] → Text
                  (Visual Embedding)        (Transformer)     (Transformer)
```

### Extended: Text-to-Sign Keypoint Generator
> Script: [`training/trainer.py`](training/trainer.py)

An additional pipeline that generates sign language keypoint sequences from text:

```
Text → TextEncoder (BERT+LoRA) → GlossAligner (CTC) ────────────┐
                                                                  │
Reference Pose → GraphPoseEncoder (GATv2) → TemporalGraphConv ──┤
                                                                  ├→ KeypointDecoder → Keypoints
Keypoints → KeypointToHeatmap → SpatialTemporalCNN (SlowFast) ──┘
```

---

## 📁 Project Structure

```
GFSLT-VLP-main/
├── configs/
│   ├── config.yaml                  # Master config for text-to-sign keypoint generator
│   └── config_gloss_free.yaml       # Config for gloss-free SLT training
├── data/
│   ├── Phonexi-2014T/               # PHOENIX-2014T label files
│   ├── processed/                   # Pre-processed data
│   ├── raw/                         # Raw data files
│   └── vocab/                       # Vocabulary files (gloss vocab, etc.)
├── models/
│   ├── full_pipeline.py             # End-to-end SignLanguageGenerator assembly
│   ├── gloss_aligner.py             # CTC-based gloss alignment module
│   ├── graph_pose_encoder.py        # GATv2 graph neural network for pose encoding
│   ├── keypoint_decoder.py          # Autoregressive Transformer keypoint decoder
│   ├── spatial_temporal_cnn.py      # SlowFast 3D CNN for spatial-temporal features
│   └── text_encoder.py              # BERT + LoRA text encoder
├── training/
│   ├── losses.py                    # Loss functions (keypoint, bone, velocity, CTC, etc.)
│   ├── scheduler.py                 # Learning rate schedulers
│   └── trainer.py                   # Full training loop for keypoint generator
├── inference/
│   ├── postprocess.py               # Keypoint post-processing & smoothing
│   └── predict.py                   # Inference pipeline
├── utils/
│   ├── metrics.py                   # Evaluation metrics
│   ├── skeleton.py                  # Skeleton definitions (MediaPipe holistic)
│   └── viz.py                       # Visualization utilities
├── tests/
│   └── test_pipeline.py             # Unit tests for the full pipeline
├── tools/
│   ├── mbart_download.py            # Download MBart tokenizer/model
│   ├── save_vlp_features.py         # Extract & save VLP features
│   └── trim_model.py               # Trim MBart model for SLT use
├── pretrain_models/
│   ├── MBart_trimmed/               # Trimmed MBart weights & tokenizer
│   └── mytran/                      # GFSLT model config & weights
├── models.py                        # Core SLT models (SLRCLIP, gloss_free_model, etc.)
├── datasets.py                      # S2T_Dataset with augmentation pipeline
├── augmentation.py                  # Data augmentation strategies
├── utils.py                         # Utility functions (metrics, noise injection, etc.)
├── definition.py                    # Global token definitions (PAD, BOS, EOS, etc.)
├── train_vlp_v2.py                  # Stage 1: Visual-Language Pre-training
├── train_slt.py                     # Stage 2: Gloss-Free SLT training
├── requirements.txt                 # Python dependencies
└── vlp_architecture_explanation.md  # Detailed architecture walkthrough
```

---

## 🚀 Getting Started

### Prerequisites

- Python ≥ 3.8
- PyTorch ≥ 1.11 with CUDA support
- GPU with ≥ 12 GB VRAM (recommended)

### 1. Clone the Repository

```bash
git clone https://github.com/OmarMul/Grad_Sign_part.git
cd Grad_Sign_part
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Prepare Pre-trained Models

Download the pre-processed MBart model weights using **one** of these methods:

**Option A** — Download from [Baidu Netdisk](https://pan.baidu.com/s/15h9dsHMPH8dXH7glZvZnng?pwd=4s1p) (extraction code: `4s1p`)

**Option B** — Run the trimming script:
```bash
python tools/trim_model.py
```

The resulting directory structure should be:
```
pretrain_models/
├── MBart_trimmed/
│   ├── config.json
│   ├── pytorch_model.bin
│   ├── sentencepiece.bpe.model
│   ├── special_tokens_map.json
│   └── tokenizer_config.json
└── mytran/
    ├── config.json
    └── pytorch_model.bin
```

### 4. Prepare Data

Download the **PHOENIX-2014T** dataset and place the frame images at the path specified in `configs/config_gloss_free.yaml`:

```yaml
data:
  img_path: /path/to/PHOENIX-2014-T/fullFrame-210x260px/
```

Label files should be placed under `data/Phonexi-2014T/`.

---

## 🏋️ Training

### Stage 1: Visual-Language Pre-training (VLP)

```bash
python train_vlp_v2.py --config configs/config_gloss_free.yaml
```

This trains the contrastive alignment and masked reconstruction objectives for 80 epochs with:
- Mini-batch size: 16 (with AMP)
- Optimizer: SGD with cosine annealing (lr: 0.01 → 1e-5)
- Input resolution: 256×256 → random crop to 224×224

### Stage 2: Gloss-Free SLT Fine-tuning

```bash
python train_slt.py --config configs/config_gloss_free.yaml
```

This fine-tunes the end-to-end model for 200 epochs with:
- Mini-batch size: 8
- Optimizer: SGD with 0.9 momentum, cosine annealing
- Cross-entropy loss with label smoothing (0.2)
- Beam search decoding (beam size: 5, length penalty: 1)

### Text-to-Sign Keypoint Generator (Extended)

```bash
python training/trainer.py model.d_model=512 training.lr=5e-4
```

Configuration is managed via Hydra; override any parameter via CLI.

---

## 📊 Results

### PHOENIX-2014T (Gloss-Free Methods)

| Method | Dev BLEU-4 | Test BLEU-4 | Test ROUGE |
|--------|-----------|------------|------------|
| NSLT | 9.58 | 10.51 | 31.80 |
| CSGCR | 15.18 | 16.47 | — |
| **GFSLT-VLP (Ours)** | **22.12** | **21.44** | **—** |
| Improvement | **+6.94** | **+4.97** | — |

### CSL-Daily (Gloss-Free Methods)

| Method | Dev BLEU-4 | Test BLEU-4 | Dev ROUGE | Test ROUGE |
|--------|-----------|------------|-----------|------------|
| NSLT+Loung | 7.96 | 7.56 | 34.28 | 34.54 |
| **GFSLT-VLP (Ours)** | **11.07** | **11.00** | **36.70** | **36.44** |
| Improvement | **+3.11** | **+3.44** | **+2.42** | **+1.90** |

> 💡 Our gloss-free method even achieves competitive results compared to most **gloss-based** methods on PHOENIX14T (e.g., SLRT: 22.38 vs. Ours: 22.12).

---

## 📐 Key Ablation Findings

| Finding | Impact |
|---------|--------|
| VLP + Strong augmentation together | +2.2 BLEU-4 (Dev) |
| Fine-tuning Visual Embedding + Transformer Encoder as unified whole | +2.23 BLEU-4 vs. separate fine-tuning |
| Strong augmentation alone (no VLP) | Can hurt performance |
| Optimal Stage 1 training: 80 epochs | Longer shows diminishing returns |
| Optimal Stage 2 training: 200 epochs | Performance saturates beyond this |

---

## 🔧 Useful Tools

| Script | Description |
|--------|-------------|
| `tools/mbart_download.py` | Download MBart tokenizer from HuggingFace |
| `tools/trim_model.py` | Trim MBart model weights for SLT |
| `tools/save_vlp_features.py` | Extract and save VLP visual features |

---

## 📚 Documentation

- [`vlp_architecture_explanation.md`](vlp_architecture_explanation.md) — In-depth explanation of the two-head VLP architecture, contrastive learning, and masked reconstruction
- [`pretrain_models/README.md`](pretrain_models/README.md) — Instructions for obtaining and setting up pre-trained model weights
- [`configs/config.yaml`](configs/config.yaml) — Full configuration reference with all tunable parameters

---

## 📖 Citation

If you find this work useful, please cite:

```bibtex
@article{zhou2023gloss,
  title={Gloss-free Sign Language Translation: Improving from Visual-Language Pretraining},
  author={Zhou, Benjia and Chen, Zhigang and Clap{\'e}s, Albert and Wan, Jun and Liang, Yanyan and Escalera, Sergio and Lei, Zhen and Zhang, Du},
  journal={arXiv preprint arXiv:2307.14768},
  year={2023}
}
```

---

## 🙏 Acknowledgements

This project builds upon the original [GFSLT-VLP](https://github.com/zhoubenjia/GFSLT-VLP) codebase. We extend it with a **Text-to-Sign Language Keypoint Generator** pipeline that includes Graph Neural Networks (GATv2), Spatial-Temporal 3D CNNs, and autoregressive Transformer decoders for sign language production.

Key dependencies:
- [MBart (facebook/mbart-large-cc25)](https://huggingface.co/facebook/mbart-large-cc25) — Multilingual denoising pre-training for neural machine translation
- [CLIP](https://github.com/openai/CLIP) — Contrastive Language-Image Pre-training (inspiration for the VLP strategy)
- [timm](https://github.com/huggingface/pytorch-image-models) — PyTorch Image Models for optimizers and schedulers
- [PyTorch Geometric](https://pytorch-geometric.readthedocs.io/) — Graph Neural Network library

---

## 📝 License

This project is available for academic and research purposes. Please refer to the original paper and repository for licensing details.
