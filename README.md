# GreenRFM: Learning a resource-efficient 3D radiology vision–language model via report-distilled diagnostic supervision

**Report-derived diagnostic supervision for efficient 3D vision–language pre-training across radiology sites.**

GreenRFM is a two-stage 3D vision–language pre-training framework that derives explicit diagnostic supervision from routine radiology reports using large language models (LLMs):

1. **Report-to-label distillation**: Routine radiology reports are parsed into structured diagnostic labels (`1` present, `0` absent, `-1` uncertain/unmentioned). Extracting labels for ~50,000 CT-RATE reports via cloud LLM API calls takes ~2 hours (<US$3).
2. **Stage 1 (Unimodal diagnostic pre-training)**: A 3D ResNet-18 image encoder (Kinetics-400 initialization, global average pooling) and a CXR-BERT text encoder are pre-trained independently on the distilled labels using masked binary cross-entropy (BCE) that excludes `-1` entries.
3. **Stage 2 (Image–text alignment with shared diagnostic supervision)**: Initialized from Stage 1, both encoders are aligned in a 768-dimensional latent space using unnormalized dot-product contrastive loss combined with a shared diagnostic classifier (masked BCE).

Two architecture configurations are supported:
- **GreenRFM** (`stem` kernel/stride `2x2x2`): Pre-trains on CT-RATE in ~24 GPU-hours on a single 24 GB GPU (e.g., NVIDIA RTX 3090).
- **GreenRFM-L** (`stem` kernel/stride `4x4x4`): Lightweight variant that pre-trains in ~4 GPU-hours with <6 GB peak VRAM.

---

## 1. Pretrained Model Weights

Download the pretrained checkpoints and place them in `checkpoints/`:

- **Chest CT (CT-RATE, 18 findings)**: [ckpt-ctrate.pt](https://github.com/SadVoxel/GreenRFM/releases/download/v1.0.0/ckpt-ctrate.pt)
- **Abdominal CT (Merlin, 30 findings)**: [ckpt-merlin.pt](https://github.com/SadVoxel/GreenRFM/releases/download/v1.0.0/ckpt-merlin.pt)

### Loading Weights in Python

Use `CTCLIP.load_pretrained()`, which automatically maps released checkpoint keys (`visual_transformer.*` → `image_encoder.*`, `text_transformer.*` → `text_encoder.*`) and verifies that all 321 encoder and projection tensors load without missing backbone weights:

```python
import torch
from models.clip import CTCLIP

model = CTCLIP(
    dim_text=768,
    dim_image=512,
    dim_latent=768,
    text_encoder_name="microsoft/BiomedVLP-CXR-BERT-specialized",
    lite_version=False,
    use_shared_classifier=False,
)
info = model.load_pretrained("checkpoints/ckpt-ctrate.pt", map_location="cpu", strict_backbone=True)
print(f"Loaded {info['loaded_keys']} tensors.")  # Expected: 321
model.eval()
```

---

## 2. System Requirements & Installation

### System Requirements
- **OS**: Linux (tested on Ubuntu 20.04/22.04); Windows/macOS supported via Python/PyTorch.
- **Python**: 3.8+ (3.9/3.10 recommended)
- **PyTorch / CUDA**: PyTorch 2.1.0+ with CUDA 12.1+ (CPU inference supported for small tests)
- **GPU**: 1×24 GB VRAM GPU for standard GreenRFM training; 1×6 GB VRAM GPU for GreenRFM-L training or inference.

### Installation
```bash
git clone https://github.com/SadVoxel/GreenRFM.git
cd GreenRFM

conda create -n greenrfm python=3.9 -y
conda activate greenrfm

pip install -r requirements.txt
```
*Note: Install the PyTorch wheel matching your local CUDA version (see [pytorch.org](https://pytorch.org/)).*

---

## 3. Quick Start (Demo)

### Inference with Pretrained Weights
After downloading `ckpt-ctrate.pt` into `checkpoints/`, run prompt-based classification on the bundled sample NIfTI volume (`demo_data/sample_ct.nii.gz`) or your own preprocessed CT volume:

```bash
# Chest CT (CT-RATE pretrained weights, 18 findings)
python demo.py --ckpt checkpoints/ckpt-ctrate.pt --preset ctrate

# Abdominal CT (Merlin pretrained weights, 30 findings)
python demo.py --ckpt checkpoints/ckpt-merlin.pt --preset merlin --input /path/to/abd_ct.nii.gz --normalize_hu
```
The script verifies checkpoint loading (`Loaded 321 tensors`), encodes positive and negative prompts for each finding, and computes unscaled dot-product probabilities.

### Installation Smoke Test (Without Downloading Weights)
To verify environment installation before downloading checkpoints:
```bash
python demo.py --lite
```
*(Without `--ckpt`, outputs come from unaligned initial weights and are only intended to verify the pipeline.)*

---

## 4. Evaluation & Feature Extraction

### Prompt-Based Diagnosis (`inference/run_zero_shot.py`)
Update dataset paths in `inference/run_zero_shot.py` (or pass `--ckpt` directly) and run:
```bash
# Chest CT on CT-RATE / RAD-ChestCT
python inference/run_zero_shot.py --dataset ct_rate --ckpt checkpoints/ckpt-ctrate.pt --prompt p3
python inference/run_zero_shot.py --dataset radchest --ckpt checkpoints/ckpt-ctrate.pt --prompt p3

# Abdominal CT on Merlin
python inference/run_zero_shot.py --dataset merlin --ckpt checkpoints/ckpt-merlin.pt --prompt p3
```

### Feature Extraction & Report-to-Volume Retrieval
1. Configure paths and `model_path` in `config/config.py` (`INFERENCE_CONFIG`).
2. Extract paired image and text embeddings:
   ```bash
   python inference/infer_feature.py
   ```
3. Evaluate report-to-volume Recall@K:
   ```bash
   python inference/report_to_volume.py --feature_dir ./features/output
   ```

---

## 5. Training & Reproduction Instructions

### Data Preprocessing
- **Chest CT (CT-RATE, RAD-ChestCT, AH-Chest)**: Resample to `1.5 × 1.5 × 3.0 mm`, clip HU to `[-1000, 200]`, linearly normalize to `[-1, 1]`, pad/crop to `240 × 240 × 120`, and use `192 × 192 × 96` crops (random crop during training, center crop during evaluation).
- **Abdominal CT (Merlin, AH-Abd)**: Resample to `1.5 × 1.5 × 3.0 mm`, clip HU to `[-1000, 1000]`, linearly normalize to `[-1, 1]`, pad/crop to `280 × 280 × 180`, and use `224 × 224 × 144` crops.
- **Label Extraction**: Use `llm_pipeline/` to extract structured diagnostic labels (`1`, `0`, `-1`) from routine reports.

### Two-Stage Training
1. **Stage 1 — Unimodal Diagnostic Pre-training (Masked BCE)**:
   ```bash
   python training/supervise_pretrain.py
   ```
   Configure `mode` (`"image"` or `"text"`), `lite_version`, and dataset paths in `training/supervise_pretrain.py`. Uncertain/unmentioned labels (`-1`) are masked from the BCE loss.

2. **Stage 2 — Image–Text Alignment with Shared Diagnostic Classifier**:
   ```bash
   python training/alignment.py
   ```
   Combines unnormalized dot-product contrastive loss with masked BCE on both image and text embeddings via the shared diagnostic classifier.

---

## 6. Project Structure

- `demo.py`: Prompt-based 3D CT inference demo supporting released checkpoints (`--ckpt`) and smoke testing.
- `models/`: 3D ResNet-18 + CXR-BERT alignment model (`clip.py`, including `load_pretrained()`) and multi-plane MRI encoder (`mr_model.py`).
- `llm_pipeline/`: Asynchronous LLM report-to-label extraction scripts for chest CT, abdominal CT, and musculoskeletal MRI.
- `training/`: Two-stage training scripts with masked BCE (`-1` exclusion) and unnormalized dot-product alignment.
- `inference/`: Prompt-based evaluation (`run_zero_shot.py`, `zero_shot.py`), feature extraction (`infer_feature.py`), and retrieval (`report_to_volume.py`).
- `data/`: Dataset loaders for CT-RATE, RAD-ChestCT, Merlin, and multi-plane MRI.
- `config/`: Default configuration and label lists (`config.py`).


