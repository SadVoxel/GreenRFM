"""Dataset implementation for Abdominal CT (AH-Abd) experiments."""

from __future__ import annotations

import glob
import math
import os
import random
from typing import Dict, List, Optional, Tuple, Union

import nibabel as nib
import numpy as np
import pandas as pd
import torch
import monai.transforms as transforms
from torch.utils.data import Dataset

__all__ = ["AHAbdDataset"]


class AHAbdDataset(Dataset):
    """
    Abdominal CT Dataset (AH-Abd).
    Combines logic for training and inference based on 'split'.
    """

    def __init__(
        self,
        data_folder: str,
        reports_csv: str,
        labels_csv: str,
        split: str = "train",
        cache_dir: Optional[str] = None,
    ) -> None:
        """
        Args:
            data_folder: Root directory containing subject folders with .nii.gz files.
            reports_csv: Path to CSV/Excel with report text.
            labels_csv: Path to CSV with classification labels.
            split: Dataset split: 'train' (first 80%), 'test' (last 20%), or 'all'.
                Defaults to 'train'.
        """
        super().__init__()
        self.data_folder = data_folder
        self.labels_csv = labels_csv
        self.split = split.strip().lower()
        if self.split not in {"train", "test", "all"}:
            raise ValueError(
                f"Unsupported split '{split}'. Expected 'train', 'test', or 'all'."
            )
        self.accession_meta = self._load_accession_text(reports_csv)
        self.samples = self._prepare_samples()
        
        if self.split == "train":
            random.shuffle(self.samples)

        # Spatial preprocessing transforms
        if self.split == "train":
            self.transform = transforms.Compose([
                transforms.ResizeWithPadOrCrop((280, 280, 180), mode="constant", constant_values=-1.0),
                transforms.RandSpatialCrop(roi_size=(224, 224, 144), random_size=False),
                transforms.ToTensor(),
            ])
        else:
            self.transform = transforms.Compose([
                transforms.ResizeWithPadOrCrop((280, 280, 180), mode="constant", constant_values=-1.0),
                transforms.CenterSpatialCrop(roi_size=(224, 224, 144)),
                transforms.ToTensor(),
            ])

    def _load_accession_text(self, csv_file: str) -> Dict[str, Dict[str, str]]:
        if csv_file.lower().endswith((".xlsx", ".xls")):
            df = pd.read_excel(csv_file)
        elif csv_file.lower().endswith(".csv"):
            df = pd.read_csv(csv_file, encoding="utf-8")
        else:
            raise ValueError("Unsupported file format for reports_csv")
            
        accession_meta = {}
        for _, row in df.iterrows():
            study_id = row.get("subject id") or row.get("subject_id")
            if not isinstance(study_id, str):
                continue
            accession_meta[study_id] = {
                "subject_id": study_id,
                "findings": str(row.get("findings_translated") or ""),
                "impression": str(row.get("impression_translated") or ""),
            }
        return accession_meta

    def _prepare_samples(self) -> List[Tuple[str, str, np.ndarray, str]]:
        samples = []
        df = pd.read_csv(self.labels_csv)
        
        # Normalize subject_id column
        if "subject id" in df.columns and "subject_id" not in df.columns:
            df = df.rename(columns={"subject id": "subject_id"})
            
        label_cols = [c for c in df.columns if c != "subject_id"]
        
        # Ensure numeric labels
        df[label_cols] = (
            df[label_cols]
            .apply(pd.to_numeric, errors="coerce")
            .fillna(0.0)
            .astype(np.float32)
        )
        # Store as list for easy access
        df["one_hot_labels"] = df[label_cols].values.tolist()
        
        # Labels dataframe for lookup
        labels_df = df

        # Deterministic split: last 20% of sorted common subject IDs form the test set
        all_ids = set(self.accession_meta.keys()) & set(labels_df["subject_id"].astype(str).tolist())
        all_accessions = sorted(list(all_ids))
        
        total = len(all_accessions)
        test_accessions = set()
        if total > 0:
            n_test = max(1, int(math.ceil(total * 0.2)))
            test_accessions = set(all_accessions[-n_test:])

        # Recursively discover NIfTI volumes
        nii_files = glob.glob(os.path.join(self.data_folder, "**", "*.nii.gz"), recursive=True)
        
        # Debug info
        print(f"[AHAbdDataset] Total .nii.gz files found: {len(nii_files)}")
        print(f"[AHAbdDataset] Total labelled subjects: {len(labels_df)}")
        print(f"[AHAbdDataset] Intersection of identifiers: {len(all_accessions)}")
        print(f"[AHAbdDataset] Test set size (last 20%): {len(test_accessions)}")

        for nii_file in nii_files:
            # Parent directory name is used as the subject/accession identifier
            parent = os.path.basename(os.path.dirname(nii_file))
            accession_number = parent
            
            meta = self.accession_meta.get(accession_number)
            if not meta:
                continue

            # Split filtering: 'train' excludes the held-out 20% test IDs,
            # 'test' keeps only test IDs, and 'all' retains every matched sample
            is_test_sample = accession_number in test_accessions

            if self.split == "test" and not is_test_sample:
                continue
            if self.split == "train" and is_test_sample:
                continue
            
            findings = meta.get("findings", "")
            impressions = meta.get("impression", "")
            text_final = self._sanitize_text(f"{findings}{impressions}")

            match = labels_df[labels_df["subject_id"] == accession_number]
            if match.empty:
                continue
            
            one_hot = np.array(match["one_hot_labels"].iloc[0], dtype=np.float32)

            if len(one_hot) > 0:
                samples.append((nii_file, text_final, one_hot, accession_number))
        
        print(f"[AHAbdDataset] Samples selected for split='{self.split}': {len(samples)}")
        return samples

    def __len__(self) -> int:
        return len(self.samples)

    def _hu_window_normalize(self, vol_np: np.ndarray) -> np.ndarray:
        # Clip to [-1000, 1000] HU and scale to [-1.0, 1.0]
        vol_np = np.clip(vol_np, -1000, 1000)
        vol_np = (vol_np / 1000).astype(np.float32)
        return vol_np

    def _sanitize_text(self, s: str) -> str:
        return s.replace('"', '').replace("'", '').replace('(', '').replace(')', '')

    def _nii_img_to_tensor(self, path: str) -> torch.Tensor:
        """
        Load a 3D abdominal CT NIfTI volume and convert it to a model input tensor.

        Dimension flow:
            - Input NIfTI array: (D, H, W)
            - Transpose (1, 2, 0): (H, W, D)
            - Add channel axis: (1, H, W, D)
            - MONAI spatial transforms (ResizeWithPadOrCrop to (280, 280, 180),
              then RandSpatialCrop / CenterSpatialCrop to (224, 224, 144)):
              (1, 224, 224, 144) in (C, H, W, D)
            - Squeeze channel, permute (2, 0, 1), and restore channel axis:
              (1, 144, 224, 224) in (C, D, H, W)
        """
        try:
            img_data = nib.load(path).get_fdata()
            if img_data.ndim != 3:
                raise ValueError(
                    f"Expected 3D volume in (D, H, W) order, got shape {img_data.shape}."
                )

            # (D, H, W) -> (H, W, D)
            img_data = np.transpose(img_data, (1, 2, 0))
            img_data = self._hu_window_normalize(img_data)

            # (H, W, D) -> (1, H, W, D) for channel-first MONAI spatial transforms
            img_data = np.expand_dims(img_data, axis=0)
            tensor = self.transform(img_data)
            if isinstance(tensor, torch.Tensor):
                # (1, H, W, D) -> (H, W, D)
                tensor = tensor.squeeze(0)

            # (H, W, D) -> (D, H, W) -> (1, D, H, W) = (1, 144, 224, 224)
            tensor = tensor.permute(2, 0, 1).unsqueeze(0)
            return tensor
        except ValueError:
            raise
        except Exception as e:
            print(f"Error loading {path}: {e}")
            # Fallback zero tensor matching output shape (1, D, H, W)
            return torch.zeros((1, 144, 224, 224), dtype=torch.float32)

    def __getitem__(self, index: int):
        nii_file, input_text, one_hot_labels, name_acc = self.samples[index]
        video_tensor = self._nii_img_to_tensor(nii_file)
        return video_tensor, input_text, one_hot_labels, name_acc


if __name__ == "__main__":
    import torch
    data_folder = "./data/abd/images"
    reports_csv = "./data/abd/reports.csv"
    labels_csv = "./data/abd/labels.csv"
    
    print("Testing AHAbdDataset (TRAIN)...")
    ds_train = AHAbdDataset(data_folder, reports_csv, labels_csv, split="train")
    print(f"Train Dataset length: {len(ds_train)}")

    print("\nTesting AHAbdDataset (TEST)...")
    ds_test = AHAbdDataset(data_folder, reports_csv, labels_csv, split="test")
    print(f"Test Dataset length: {len(ds_test)}")

    print(f"\nTotal Dataset Coverage: {len(ds_train) + len(ds_test)}")
    
    if len(ds_train) > 0:
        item = ds_train[0]
        # video_tensor, input_text, one_hot_labels, name_acc
        print(f"\nExample Item:")
        print(f"Tensor shape: {item[0].shape}")
        print(f"Text: {item[1][:50]}...")
        print(f"Labels: {item[2]}")
        print(f"Accession: {item[3]}")
