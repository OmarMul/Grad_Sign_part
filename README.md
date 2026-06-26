# GFSLT-VLP: Gloss-Free Sign Language Translation

Sign language translation system using Visual-Language Pretraining (VLP).  
Based on the ICCV'23 paper: *"Gloss-Free Sign Language Translation: Improving from Visual-Language Pretraining"*

# 🤟 Text-to-Sign Language Keypoint Generator

A production-ready deep learning system that translates natural language text into sign language by generating temporally coherent 3D body/hand/face keypoint sequences as structured JSON output.

## Architecture Overview

```mermaid
graph LR
    A["📝 Input Text"] --> B["🔤 BERT + LoRA<br/>Text Encoder"]
    B --> C["📋 CTC Gloss Aligner"]
    B --> G["🎯 Keypoint Decoder<br/>(GPT-style + RoPE)"]
    C --> |"Gloss Sequence"| G
    
    D["🦴 Reference Pose"] --> E["🕸️ GATv2<br/>Graph Pose Encoder"]
    E --> F["⏱️ Temporal<br/>Graph Conv"]
    F --> G
    
    D --> H["🔥 Keypoint → Heatmap"]
    H --> I["🎬 SlowFast<br/>3D CNN"]
    I --> G
    
    G --> J["📊 3D Keypoints<br/>(x, y, z, conf)"]
    J --> K["🔧 Post-Processing"]
    K --> L["📄 JSON Output"]
```

### Model Components

| Component | Module | Description |
|-----------|--------|-------------|
| Text Encoder | `models/text_encoder.py` | BERT-base-uncased with LoRA adapters (rank=16) |
| Gloss Aligner | `models/gloss_aligner.py` | 2-layer Transformer + CTC decoder |
| Graph Pose Encoder | `models/graph_pose_encoder.py` | 3-layer GATv2Conv (4 heads) with residual connections |
| Temporal Graph Conv | `models/graph_pose_encoder.py` | 1D temporal conv + spatial GATv2 mixing |
| Spatial-Temporal CNN | `models/spatial_temporal_cnn.py` | SlowFast dual-pathway 3D CNN |
| Keypoint Decoder | `models/keypoint_decoder.py` | 6-layer causal Transformer with RoPE + multi-source cross-attention |
| Full Pipeline | `models/full_pipeline.py` | End-to-end composition of all components |

### Skeleton Configuration

The default skeleton uses **131 joints** (in-between simplified and full MediaPipe):

- **33** body joints (MediaPipe Pose)
- **21 × 2** hand joints (left + right)
- **56** key face landmarks (eyebrows, eyes, nose, lips, jaw)

Also supports `mediapipe_holistic_73` (no face) and `mediapipe_full_543` (468 face landmarks).

---

## Installation

```bash
# 1. Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
# venv\Scripts\activate   # Windows

# 2. Install PyTorch (adjust for your CUDA version)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# 3. Install PyTorch Geometric
pip install torch_geometric

# 4. Install remaining dependencies
cd sign_language_gen
pip install -r requirements.txt
```

### System Requirements

- Python 3.10+
- PyTorch 2.0+ with CUDA support (recommended)
- ~8 GB VRAM for default config, ~4 GB for lite config
- 16 GB RAM minimum

---

## Quick Start

### Dry-Run Inference (No Model Weights Needed)

```bash
python inference/predict.py \
    --text "Hello, how are you?" \
    --dry_run \
    --output_path outputs/keypoints/
```

This generates a JSON file with random keypoints to validate the pipeline.

### Dry-Run Training

```bash
python -m training.trainer --dry_run --epochs 2 --batch_size 2
```

Runs 2 epochs with random dummy data to verify the full training loop.

### Inference with a Trained Model

```bash
python inference/predict.py \
    --text "Hello, how are you?" \
    --model_path checkpoints/best_model.pt \
    --sign_language ASL \
    --output_path outputs/keypoints/ \
    --smooth True \
    --max_frames 100 \
    --fps 25
```

---

## Dataset Preparation

### Phoenix-2014T

1. Download from [the official site](https://www-i6.informatik.rwth-aachen.de/~koller/RWTH-PHOENIX-2014-T/)
2. Extract to `data/raw/phoenix2014t/`
3. Expected structure:
   ```
   data/raw/phoenix2014t/
   ├── annotations/
   │   ├── train.corpus.csv
   │   ├── dev.corpus.csv
   │   └── test.corpus.csv
   └── features/
       └── fullFrame-210x260px/
   ```

### How2Sign

1. Download from [the official site](https://how2sign.github.io/)
2. Extract to `data/raw/how2sign/`
3. Expected structure:
   ```
   data/raw/how2sign/
   ├── video_and_keypoint/
   │   └── *.mp4
   └── sentence_level/
       └── *.csv
   ```

---

## Configuration

All hyperparameters are managed via `configs/config.yaml` with Hydra.

### Key Config Sections

```yaml
# Skeleton: 131 joints (default), 73 (lite), or 543 (full)
skeleton:
  skeleton_type: mediapipe_holistic_131
  total_joints: 131

# Model dimensions
model:
  text_encoder:
    backbone: bert-base-uncased
    d_model: 768
    lora_r: 16
  keypoint_decoder:
    d_decoder: 512
    num_layers: 6

# Loss weights
loss:
  lambda_keypoint: 1.0
  lambda_bone: 0.5
  lambda_velocity: 0.3
  lambda_ctc: 1.0
  lambda_confidence: 0.2

# Lite profile (smaller model for development)
lite:
  enabled: false
  d_model: 384
  d_decoder: 256
  num_decoder_layers: 3
```

### CLI Override Example

```bash
python -m training.trainer \
    model.text_encoder.d_model=512 \
    training.lr=5e-4 \
    training.batch_size=8
```

---

## Training

```bash
# Single GPU
python -m training.trainer

# Multi-GPU (DDP)
torchrun --nproc_per_node=4 -m training.trainer

# Resume from checkpoint
python -m training.trainer --checkpoint checkpoints/checkpoint_epoch_10.pt
```

### Training Features

- Mixed precision (FP16/BF16) via `torch.amp.autocast`
- Gradient clipping at 1.0
- AdamW optimizer with weight decay 0.01
- Linear warmup (500 steps) → cosine decay to 1e-6
- Checkpoint saving: every epoch + best model by MPJPE
- DDP multi-GPU support

---

## Output JSON Schema

Every prediction is saved as a structured JSON file:

```json
{
  "text_input": "Hello, how are you?",
  "gloss_sequence": ["HELLO", "HOW", "YOU", "FEEL"],
  "num_frames": 48,
  "fps": 25,
  "skeleton_type": "mediapipe_holistic_131",
  "frames": [
    {
      "frame_id": 0,
      "timestamp_ms": 0.0,
      "sign_unit": "HELLO",
      "keypoints": {
        "body": [
          {"id": 0, "name": "nose", "x": 0.512, "y": 0.324, "z": -0.021, "confidence": 0.97}
        ],
        "left_hand": [...],
        "right_hand": [...],
        "face": [...]
      }
    }
  ],
  "metadata": {
    "model_version": "1.0.0",
    "language": "en",
    "sign_language": "ASL",
    "generated_at": "2025-01-01T00:00:00Z"
  }
}
```

Validated using Pydantic models defined in `inference/predict.py`.

---

## Evaluation Metrics

| Metric | Description | Module |
|--------|-------------|--------|
| MPJPE | Mean Per Joint Position Error (mm) | `utils/metrics.py` |
| PCK@50 / PCK@100 | Percentage of Correct Keypoints | `utils/metrics.py` |
| DTW | Dynamic Time Warping distance | `utils/metrics.py` |
| Sign Boundary F1 | Precision/Recall/F1 on sign boundaries | `utils/metrics.py` |

---

## Testing

```bash
# Run all tests
pytest tests/test_pipeline.py -v

# Run specific test class
pytest tests/test_pipeline.py::TestTextEncoder -v

# Run with coverage
pytest tests/test_pipeline.py --cov=models --cov=training --cov=inference --cov=utils
```

---

## Project Structure

```
├── train_vlp_v2.py          # Stage 1: VLP pretraining (visual encoder + text decoder)
├── train_slt.py             # Stage 2: Sign Language Translation (downstream task)
├── models.py                # Model architectures (SLRCLIP, gloss_free_model, etc.)
├── datasets.py              # S2T_Dataset — loads video frames and text labels
├── utils.py                 # Utilities (distributed training, metrics, visualization)
├── definition.py            # Global constants (PAD, UNK, BOS, EOS tokens)
├── augmentation.py          # Video augmentation (Brightness, Color, Contrast, Sharpness)
├── configs/
│   └── config_gloss_free.yaml   # Training configuration
├── data/
│   └── Phonexi-2014T/          # Dataset label files (train/dev/test)
├── pretrain_models/
│   ├── MBart_trimmed/          # Trimmed MBart tokenizer + config
│   └── mytran/                 # Custom transformer config
├── tools/
│   ├── trim_model.py           # Trim MBart model to project vocabulary
│   ├── mbart_download.py       # Download MBart weights from HuggingFace
│   └── save_vlp_features.py    # Extract and save VLP features
├── log/
│   ├── vlp.log                 # VLP pretraining log
│   └── slt.log                 # SLT training log
└── requirements.txt            # Python dependencies
```

## Setup

```bash
conda create -n gfslt python==3.8
conda activate gfslt
pip install -r requirements.txt
```

## Training Pipeline

### Stage 1 — VLP Pretraining (Visual Encoder + Text Decoder)

Pre-trains the visual encoder and text decoder using contrastive learning (CLIP) combined with masked self-supervised learning.

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 python -m torch.distributed.launch \
    --nproc_per_node=4 --master_port=1236 --use_env \
    train_vlp_v2.py --batch-size 4 --epochs 80 --opt sgd --lr 0.01 \
    --output_dir out/vlp_v2 \
    --training-refurbish True --noise-rate 0.15 \
    --noise-type omit_last --random-shuffle False
```

### Stage 2 — Sign Language Translation

Fine-tunes the full model on the downstream SLT task using the pretrained checkpoint.

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 python -m torch.distributed.launch \
    --nproc_per_node=4 --master_port=1236 --use_env \
    train_slt.py --batch-size 2 --epochs 200 --opt sgd --lr 0.01 \
    --output_dir out/Gloss-Free \
    --finetune ./out/vlp_v2/checkpoint.pth
```

### Evaluation

```bash
CUDA_VISIBLE_DEVICES=0 python -m torch.distributed.launch \
    --nproc_per_node=1 --master_port=1236 --use_env \
    train_slt.py --batch-size 2 --epochs 200 --opt sgd --lr 0.01 \
    --output_dir out/Gloss-Free \
    --resume out/Gloss-Free/best_checkpoint.pth --eval
```

## Citation

```bibtex
@InProceedings{Zhou_2023_ICCV,
    author    = {Zhou, Benjia and Chen, Zhigang and Clap\'es, Albert and Wan, Jun and Liang, Yanyan and Escalera, Sergio and Lei, Zhen and Zhang, Du},
    title     = {Gloss-Free Sign Language Translation: Improving from Visual-Language Pretraining},
    booktitle = {Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)},
    month     = {October},
    year      = {2023},
    pages     = {20871-20881}
}
```
sign_language_gen/
├── configs/
│   └── config.yaml              # All hyperparameters & paths
├── data/
│   ├── raw/                     # Raw datasets
│   ├── processed/               # Preprocessed keypoint sequences
│   └── vocab/
│       └── gloss_vocab.json     # 504-token ASL gloss vocabulary
├── models/
│   ├── text_encoder.py          # BERT + LoRA text encoder
│   ├── gloss_aligner.py         # CTC-based gloss aligner
│   ├── graph_pose_encoder.py    # GATv2 GNN + Temporal Graph Conv
│   ├── spatial_temporal_cnn.py  # SlowFast 3D CNN
│   ├── keypoint_decoder.py      # Autoregressive Transformer decoder
│   └── full_pipeline.py         # End-to-end model assembly
├── training/
│   ├── trainer.py               # Training loop (AMP, DDP, checkpoints)
│   ├── losses.py                # 5 loss components + combined loss
│   └── scheduler.py             # Warmup + cosine decay LR scheduler
├── inference/
│   ├── predict.py               # CLI + Pydantic schema + predictor
│   └── postprocess.py           # Smoothing, normalization, filtering
├── utils/
│   ├── skeleton.py              # 131/73/543-joint skeleton definitions
│   ├── viz.py                   # 2D/3D visualization & animation
│   └── metrics.py               # MPJPE, PCK, DTW, Sign Boundary F1
├── outputs/keypoints/           # Generated JSON files
├── checkpoints/                 # Saved model weights
├── tests/
│   └── test_pipeline.py         # Comprehensive unit tests
├── requirements.txt
└── README.md
```

---

## Loss Functions

The training objective is a weighted combination of five losses:

```
L = λ₁·L_keypoint + λ₂·L_bone + λ₃·L_velocity + λ₄·L_ctc + λ₅·L_confidence
```

| Loss | Type | Purpose |
|------|------|---------|
| L_keypoint | Smooth L1 | Joint coordinate accuracy |
| L_bone | MSE | Anatomical bone length consistency |
| L_velocity | L2 | Temporal smoothness (anti-jitter) |
| L_ctc | CTC | Text-to-gloss alignment |
| L_confidence | BCE | Joint visibility prediction |

---

## References

- **BERT**: Devlin et al., *"BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding"*, 2019
- **LoRA**: Hu et al., *"LoRA: Low-Rank Adaptation of Large Language Models"*, 2021
- **GATv2**: Brody et al., *"How Attentive are Graph Attention Networks?"*, ICLR 2022
- **SlowFast**: Feichtenhofer et al., *"SlowFast Networks for Video Recognition"*, ICCV 2019
- **RoPE**: Su et al., *"RoFormer: Enhanced Transformer with Rotary Position Embedding"*, 2021
- **CTC**: Graves et al., *"Connectionist Temporal Classification"*, ICML 2006
- **MediaPipe**: Lugaresi et al., *"MediaPipe: A Framework for Building Perception Pipelines"*, 2019
- **Phoenix-2014T**: Camgoz et al., *"Neural Sign Language Translation"*, CVPR 2018
- **How2Sign**: Duarte et al., *"How2Sign: A Large-scale Multimodal Dataset for Continuous ASL"*, CVPR 2021

---

## License

This project is for academic and research use.
