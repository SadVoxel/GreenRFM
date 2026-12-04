import argparse
import os
import sys
import warnings

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import BertTokenizer

# Add repository root to sys.path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

try:
    from models.clip import CTCLIP
except ImportError:
    print("Warning: Could not import CTCLIP from models.clip. Please run from the GreenRFM root directory.")
    sys.exit(1)

warnings.filterwarnings("ignore")

DEFAULT_BERT_NAME = "microsoft/BiomedVLP-CXR-BERT-specialized"

PRESETS = {
    "ctrate": {
        "name": "Chest CT (CT-RATE, 18 findings)",
        "crop_shape": (192, 192, 96),  # (H, W, D)
        "hu_range": (-1000.0, 200.0),
        "pathologies": [
            "Medical material", "Arterial wall calcification", "Cardiomegaly",
            "Pericardial effusion", "Coronary artery wall calcification",
            "Hiatal hernia", "Lymphadenopathy", "Emphysema", "Atelectasis",
            "Lung nodule", "Lung opacity", "Pulmonary fibrotic sequela",
            "Pleural effusion", "Mosaic attenuation pattern",
            "Peribronchial thickening", "Consolidation", "Bronchiectasis",
            "Interlobular septal thickening",
        ],
    },
    "merlin": {
        "name": "Abdominal CT (Merlin, 30 findings)",
        "crop_shape": (224, 224, 144),  # (H, W, D)
        "hu_range": (-1000.0, 1000.0),
        "pathologies": [
            "submucosal edema", "renal hypodensities", "aortic valve calcification",
            "coronary calcification", "thrombosis", "metastatic disease",
            "pancreatic atrophy", "renal cyst", "osteopenia",
            "surgically absent gallbladder", "atelectasis", "abdominal aortic aneurysm",
            "anasarca", "hiatal hernia", "lymphadenopathy", "prostatomegaly",
            "biliary ductal dilation", "cardiomegaly", "splenomegaly", "hepatomegaly",
            "atherosclerosis", "ascites", "pleural effusion", "hepatic steatosis",
            "appendicitis", "gallstones", "hydronephrosis", "bowel obstruction",
            "free air", "fracture",
        ],
    },
}


def center_crop_or_pad(vol: torch.Tensor, target_shape):
    """Center-crop or symmetrically pad a 3D volume tensor [H, W, D] to target_shape."""
    h, w, d = vol.shape
    th, tw, td = target_shape

    hs = max((h - th) // 2, 0)
    ws = max((w - tw) // 2, 0)
    ds = max((d - td) // 2, 0)
    vol = vol[hs:hs + th, ws:ws + tw, ds:ds + td]

    pad_h = th - vol.shape[0]
    pad_w = tw - vol.shape[1]
    pad_d = td - vol.shape[2]
    pad_h_before, pad_h_after = pad_h // 2, pad_h - pad_h // 2
    pad_w_before, pad_w_after = pad_w // 2, pad_w - pad_w // 2
    pad_d_before, pad_d_after = pad_d // 2, pad_d - pad_d // 2

    return F.pad(
        vol,
        (pad_d_before, pad_d_after, pad_w_before, pad_w_after, pad_h_before, pad_h_after),
        value=-1.0,
    )


class DemoDataset(Dataset):
    def __init__(self, data_path, preset="ctrate", num_samples=1, normalize_hu=False):
        self.data_path = data_path
        self.preset = PRESETS[preset]
        self.pathologies = self.preset["pathologies"]
        self.crop_shape = self.preset["crop_shape"]
        self.hu_range = self.preset["hu_range"]
        self.num_samples = num_samples
        self.normalize_hu = normalize_hu

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        if os.path.exists(self.data_path):
            nii_img = nib.load(self.data_path)
            data = nii_img.get_fdata().astype(np.float32)
            if self.normalize_hu:
                hu_min, hu_max = self.hu_range
                data = np.clip(data, hu_min, hu_max)
                if hu_max == 200.0:
                    data = (data + 400.0) / 600.0
                else:
                    data = data / 1000.0
            vol = center_crop_or_pad(torch.from_numpy(data), self.crop_shape)
            # [H, W, D] -> [1, D, H, W]
            image = vol.permute(2, 0, 1).unsqueeze(0)
        else:
            th, tw, td = self.crop_shape
            image = torch.randn(1, td, th, tw)

        return {"image": image}


def run_demo(ckpt=None, preset="ctrate", input_path=None, text_encoder=None, lite=False, normalize_hu=False):
    preset_cfg = PRESETS[preset]
    mode_label = "Pretrained Weights" if ckpt else "Unaligned Smoke Test (No Checkpoint)"
    print("=" * 68)
    print(f"  GreenRFM Demo | {preset_cfg['name']} | {mode_label}")
    print("=" * 68)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    if ckpt and lite:
        raise ValueError(
            "Released checkpoints (ckpt-ctrate.pt / ckpt-merlin.pt) use the standard "
            "GreenRFM stem (stride 2x2x2). Omit --lite when loading released weights."
        )

    bert_name = text_encoder or (DEFAULT_BERT_NAME if ckpt else "bert-base-uncased")
    print(f"\n[1/4] Initializing GreenRFM (text_encoder={bert_name}, lite={lite})...")
    model = CTCLIP(
        dim_text=768,
        dim_image=512,
        dim_latent=768,
        num_classes=len(preset_cfg["pathologies"]),
        text_encoder_name=bert_name,
        lite_version=lite,
        use_shared_classifier=False,
    ).to(device)
    tokenizer = BertTokenizer.from_pretrained(bert_name)

    if ckpt:
        print(f"      Loading pretrained checkpoint: {ckpt}")
        load_info = model.load_pretrained(ckpt, map_location=device, strict_backbone=True)
        print(
            f"      Loaded {load_info['loaded_keys']} tensors "
            f"(ignored extra keys: {len(load_info['ignored_extra_keys'])})."
        )
    else:
        print("      [Notice] No --ckpt supplied; running installation smoke test with unaligned weights.")
        print("      Download released weights from GitHub Releases (v1.0.0) and run:")
        print("        python demo.py --ckpt checkpoints/ckpt-ctrate.pt --preset ctrate")

    model.eval()

    print("\n[2/4] Preparing Volume...")
    demo_file = input_path or os.path.join(os.path.dirname(__file__), "demo_data", "sample_ct.nii.gz")
    dataset = DemoDataset(data_path=demo_file, preset=preset, num_samples=1, normalize_hu=normalize_hu)
    dataloader = DataLoader(dataset, batch_size=1, shuffle=False)
    print(f"      Input volume: {demo_file}")
    if not os.path.exists(demo_file):
        print("      [Warning] Volume file not found. Falling back to synthetic noise.")

    pathologies = preset_cfg["pathologies"]
    pos_prompts = [f"There is {p}." for p in pathologies]
    neg_prompts = [f"There is no {p}." for p in pathologies]

    print(f"\n[3/4] Encoding {len(pathologies)} positive/negative prompt pairs...")
    with torch.no_grad():
        pos_inputs = tokenizer(pos_prompts, return_tensors="pt", padding=True, truncation=True, max_length=128).to(device)
        neg_inputs = tokenizer(neg_prompts, return_tensors="pt", padding=True, truncation=True, max_length=128).to(device)
        pos_emb = model(text_input=pos_inputs, return_latents=True)["text_latents"]
        neg_emb = model(text_input=neg_inputs, return_latents=True)["text_latents"]

    print("\n[4/4] Running Prompt-Based Inference (unscaled dot product)...")
    with torch.no_grad():
        for batch_idx, batch in enumerate(dataloader):
            images = batch["image"].to(device)
            img_feat = model(image_input=images, return_latents=True)["image_latents"]

            sim_pos = img_feat @ pos_emb.T
            sim_neg = img_feat @ neg_emb.T
            logits = torch.stack([sim_pos, sim_neg], dim=-1)
            probs = F.softmax(logits, dim=-1)[:, :, 0]

            print(f"      Batch {batch_idx + 1}: volume shape {tuple(images.shape)}")
            for i, p_name in enumerate(pathologies):
                print(f"        - {p_name}: {probs[0, i].item():.4f}")

    print("\n" + "=" * 68)
    print("  Demo Completed Successfully!")
    print("=" * 68)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="GreenRFM Prompt-Based 3D CT Inference Demo")
    parser.add_argument("--ckpt", type=str, default=None, help="Path to pretrained checkpoint (ckpt-ctrate.pt or ckpt-merlin.pt)")
    parser.add_argument("--preset", type=str, default="ctrate", choices=["ctrate", "merlin"], help="Label set and crop preset")
    parser.add_argument("--input", type=str, default=None, help="Optional path to a NIfTI (.nii.gz) 3D CT volume")
    parser.add_argument("--text_encoder", type=str, default=None, help="Override HuggingFace BERT model name or local path")
    parser.add_argument("--lite", action="store_true", help="Use stride-4 GreenRFM-L stem (smoke test only)")
    parser.add_argument("--normalize_hu", action="store_true", help="Apply HU window clipping and [-1, 1] normalization to raw HU NIfTI input")
    args = parser.parse_args()

    run_demo(
        ckpt=args.ckpt,
        preset=args.preset,
        input_path=args.input,
        text_encoder=args.text_encoder,
        lite=args.lite,
        normalize_hu=args.normalize_hu,
    )
