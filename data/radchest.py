import os
import glob
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset
import torchvision.transforms as transforms
from functools import partial
import monai.data as data
from typing import Optional, List, Tuple

class RadChestCTDataset(data.PersistentDataset):
    def __init__(self, 
                 data_folder: str, 
                 labels_csv: str, 
                 min_slices=20, 
                 resize_dim=500, 
                 target_shape=(192,192,96)):
        self.data_folder = data_folder
        self.labels_csv = labels_csv
        self.min_slices = min_slices
        self.target_shape = target_shape

        self.transform = transforms.Compose([
            transforms.Resize((resize_dim,resize_dim)),
            transforms.ToTensor()
        ])
        
        self.samples = self.prepare_samples()
        
    def prepare_samples(self):
        samples = []
        accession_folder = glob.glob(os.path.join(self.data_folder, '*')) # Files
        
        # Read labels
        if not os.path.exists(self.labels_csv):
            print(f"Warning: Label CSV {self.labels_csv} not found.")
            return []
            
        test_df = pd.read_csv(self.labels_csv)
        if 'NoteAcc_DEID' not in test_df.columns:
            raise ValueError(
                f"labels_csv '{self.labels_csv}' must contain a 'NoteAcc_DEID' column."
            )

        test_label_cols = list(test_df.columns[1:])
        label_map = {}
        for _, row in test_df.iterrows():
            acc = str(row['NoteAcc_DEID'])
            labels = row[test_label_cols].values.astype(np.float32)
            label_map[acc] = labels

        for nii_file in accession_folder:
            # Extract accession ID from filename stem (e.g. <accession>.npz or <accession>.nii.gz)
            basename = os.path.basename(nii_file)
            accession_number = basename.split(".")[0]
            
            if accession_number in label_map:
                samples.append((nii_file, label_map[accession_number]))
        
        return samples

    def __len__(self):
        return len(self.samples)

    def nii_img_to_tensor(self, path):
        """
        Load a 3D chest CT volume (.npz with key 'arr_0' or NIfTI) and convert it
        to a normalized model input tensor.

        Input requirements:
            - 3D volume in (D, H, W) axis order, pre-scaled as HU / 1000.0.

        Dimension and intensity flow:
            - Transpose (1, 2, 0): (D, H, W) -> (H, W, D)
            - Restore HU (* 1000.0), clip to [-1000, 200] HU, and linearly normalize
              to [-1.0, 1.0] via (hu + 400.0) / 600.0
            - Center-crop or symmetrically pad with -1.0 to target_shape (H, W, D)
            - Permute (2, 0, 1) and add channel dim: (1, D, H, W)
        """
        if path.endswith('.npz'):
            img_data = np.load(path)['arr_0']
        else:
            import nibabel as nib
            img_data = nib.load(path).get_fdata()

        img_data = np.asarray(img_data, dtype=np.float32)
        if img_data.ndim != 3:
            raise ValueError(f"Expected a 3D volume in (D, H, W) order, got shape {img_data.shape}.")
        if img_data.size == 0:
            raise ValueError(f"Input volume '{path}' is empty.")
        if not np.isfinite(img_data).all():
            raise ValueError(f"Input volume '{path}' contains NaN or infinite values.")
        max_abs = float(np.max(np.abs(img_data)))
        if max_abs > 50.0:
            raise ValueError(
                f"Input volume '{path}' max absolute value is {max_abs:.2f}, which exceeds the "
                "expected pre-scaled (HU / 1000.0) range."
            )

        # (D, H, W) -> (H, W, D)
        img_data = np.transpose(img_data, (1, 2, 0))

        # Restore HU from HU / 1000.0, clip to [-1000, 200], and map to [-1.0, 1.0]
        img_data = img_data * 1000.0
        hu_min, hu_max = -1000.0, 200.0
        img_data = np.clip(img_data, hu_min, hu_max)
        img_data = ((img_data + 400.0) / 600.0).astype(np.float32)

        tensor = torch.tensor(img_data) # [H, W, D]
        
        # Crop/Pad
        target_shape = self.target_shape # (192,192,96)
        h, w, d = tensor.shape
        dh, dw, dd = target_shape
        
        h_start = max((h - dh) // 2, 0)
        h_end = min(h_start + dh, h)
        w_start = max((w - dw) // 2, 0)
        w_end = min(w_start + dw, w)
        d_start = max((d - dd) // 2, 0)
        d_end = min(d_start + dd, d)

        tensor = tensor[h_start:h_end, w_start:w_end, d_start:d_end]

        pad_h = dh - tensor.size(0)
        pad_w = dw - tensor.size(1)
        pad_d = dd - tensor.size(2)
        
        # symmetric padding
        pad_h_before = pad_h // 2
        pad_h_after = pad_h - pad_h_before
        pad_w_before = pad_w // 2
        pad_w_after = pad_w - pad_w_before
        pad_d_before = pad_d // 2
        pad_d_after = pad_d - pad_d_before

        tensor = torch.nn.functional.pad(
            tensor, 
            (pad_d_before, pad_d_after, pad_w_before, pad_w_after, pad_h_before, pad_h_after), 
            value=-1
        )

        # (H, W, D) -> (D, H, W) -> (1, D, H, W)
        tensor = tensor.permute(2, 0, 1).unsqueeze(0)
        return tensor

    def __getitem__(self, index):
        nii_file, labels = self.samples[index]
        video_tensor = self.nii_img_to_tensor(nii_file)
        basename = os.path.basename(nii_file).split(".")[0]
        
        return video_tensor, labels, basename

if __name__ == "__main__":
    from torch.utils.data import DataLoader
    
    # Define paths
    data_folder = "./data/radchest/images"
    labels_csv = "./data/radchest/labels.csv"
    
    print(f"Checking data folder: {data_folder}")
    if not os.path.exists(data_folder):
        print("Data folder not found!")
        
    print(f"Checking labels csv: {labels_csv}")
    if not os.path.exists(labels_csv):
        print("Labels CSV not found!")

    # Initialize dataset
    try:
        print("Initializing dataset...")
        dataset = RadChestCTDataset(data_folder, labels_csv)
        print(f"Dataset length: {len(dataset)}")
        
        if len(dataset) > 0:
            # Create dataloader
            dataloader = DataLoader(dataset, batch_size=2, shuffle=True)
            
            # Test one batch
            print("Testing one batch...")
            for batch in dataloader:
                # __getitem__ returns: video_tensor, labels, basename
                images, labels, accessions = batch
                print("Image shape:", images.shape)
                print("Labels shape:", labels.shape)
                print("Accessions:", accessions)
                break
        else:
            print("Dataset is empty. Check paths and matching logic.")
            
    except Exception as e:
        print(f"An error occurred: {e}")
