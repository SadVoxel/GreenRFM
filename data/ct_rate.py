
import os
import glob
import torch
import pandas as pd
import numpy as np
import tqdm
import monai.transforms as transforms
import monai.data as data
import random
import math

class CTRATEDataset(data.PersistentDataset):
    def __init__(self, data_folder, reports_csv, labels_csv, cache_dir=None, section="train"):
        self.data_folder = data_folder
        self.labels_csv = labels_csv
        self.reports_csv = reports_csv
        self.section = section
        
        # Load Metadatas
        self.accession_to_text = self._load_accession_text(reports_csv)
        self.samples = self._prepare_samples()

        if section == "train":
            random.shuffle(self.samples)

        # Transformation pipeline
        # CT-RATE: [-1000, 200]
        # Crop 192x192x96 for training
        if section == "train":
             self.transform = transforms.Compose([
                transforms.ResizeWithPadOrCrop((240, 240, 120)),
                transforms.RandSpatialCrop(roi_size=(192, 192, 96), random_size=False),
                transforms.ToTensor(),
            ])
        else:
             self.transform = transforms.Compose([
                transforms.CenterSpatialCrop((192, 192, 96)),
                transforms.ToTensor(),
            ])
        
        super().__init__(data=self.samples, transform=self.transform, cache_dir=cache_dir)


    def _load_accession_text(self, csv_file):
        df = pd.read_csv(csv_file)
        accession_to_text = {}
        # Expected columns: VolumeName, Findings_EN, Impressions_EN
        for _, row in df.iterrows():
            accession_to_text[row['VolumeName']] = (row.get("Findings_EN", ""), row.get("Impressions_EN", ""))
        return accession_to_text

    def _prepare_samples(self):
        samples = []
        patient_folders = glob.glob(os.path.join(self.data_folder, '*'))

        df = pd.read_csv(self.labels_csv)
        if "VolumeName" not in df.columns:
            raise ValueError(f"labels_csv '{self.labels_csv}' must contain a 'VolumeName' column.")

        label_cols = [c for c in df.columns if c != "VolumeName"]
        if not label_cols:
            raise ValueError(f"labels_csv '{self.labels_csv}' must contain at least one label column.")

        # Label semantics: 1.0 = positive, 0.0 = negative, -1.0 = uncertain/unmentioned
        # (masked out by masked_bce_with_logits during supervised training).
        # Missing or empty entries are treated as negative (0.0).
        raw_labels = df[label_cols]
        numeric_labels = raw_labels.apply(pd.to_numeric, errors="coerce")
        invalid_non_numeric = raw_labels.notna() & numeric_labels.isna()
        if invalid_non_numeric.any().any():
            bad_cols = list(raw_labels.columns[invalid_non_numeric.any()])
            raise ValueError(
                f"Non-numeric label values found in '{self.labels_csv}' columns: {bad_cols}."
            )

        numeric_labels = numeric_labels.fillna(0.0)
        valid_values = {-1.0, 0.0, 1.0}
        unique_values = set(np.unique(numeric_labels.to_numpy(dtype=np.float32)).tolist())
        unexpected_values = unique_values - valid_values
        if unexpected_values:
            raise ValueError(
                f"Unexpected label values {sorted(unexpected_values)} in '{self.labels_csv}'. "
                "Expected values in {-1, 0, 1} (with missing cells filled as 0)."
            )
        df[label_cols] = numeric_labels
        
        # Create a dictionary for fast lookup
        label_dict = df.set_index("VolumeName")[label_cols].to_dict('index')

        for patient_folder in tqdm.tqdm(patient_folders):
            accession_folders = glob.glob(os.path.join(patient_folder, '*'))
            for accession_folder in accession_folders:
                nii_files = glob.glob(os.path.join(accession_folder, '*.npz'))
                
                for nii_file in nii_files:
                    # Map .npz filename to the .nii.gz VolumeName key used in metadata CSVs
                    accession_number = os.path.basename(nii_file).replace(".npz", ".nii.gz")
                    
                    if accession_number not in self.accession_to_text:
                        continue
                        
                    if accession_number not in label_dict:
                        continue
                        
                    findings, impressions = self.accession_to_text[accession_number]
                    text_final = f"{findings or ''} {impressions or ''}".strip()
                    
                    labels = np.array(list(label_dict[accession_number].values()), dtype=np.float32)
                    
                    samples.append({
                        "image": nii_file,
                        "text": text_final,
                        "labels": labels,
                        "accession": accession_number
                    })
        return samples

    def _hu_window_normalize(self, vol_np):
        """
        Restore Hounsfield Units (HU) from pre-scaled CT-RATE volumes and normalize
        the chest CT window to [-1.0, 1.0].

        Args:
            vol_np: 3D numpy array stored in units of HU / 1000.0 (typically within
                [-1.0, 4.0]). Raw unscaled HU volumes (e.g. [-1000, 1000]) are rejected.

        Returns:
            3D float32 numpy array clipped to [-1000, 200] HU and linearly mapped to
            [-1.0, 1.0] via (hu + 400.0) / 600.0.
        """
        vol_np = np.asarray(vol_np, dtype=np.float32)
        if vol_np.ndim != 3:
            raise ValueError(f"Expected a 3D volume, got shape {vol_np.shape}.")
        if vol_np.size == 0:
            raise ValueError("Input CT-RATE volume is empty.")
        if not np.isfinite(vol_np).all():
            raise ValueError("Input CT-RATE volume contains NaN or infinite values.")
        max_abs = float(np.max(np.abs(vol_np)))
        if max_abs > 50.0:
            raise ValueError(
                f"Input volume max absolute value is {max_abs:.2f}, which exceeds the expected "
                "pre-scaled (HU / 1000.0) range. Pass volumes scaled by 1/1000 rather than raw HU."
            )

        vol_hu = vol_np * 1000.0
        vol_hu = np.clip(vol_hu, -1000.0, 200.0)
        vol_norm = (vol_hu + 400.0) / 600.0
        return vol_norm.astype(np.float32)

    def __getitem__(self, index):
        sample = self.samples[index]
        
        try:
             # Load image
            img_data = np.load(sample['image'])['arr_0']
            img_data = np.transpose(img_data, (1, 2, 0)) # HWD
            img_data = self._hu_window_normalize(img_data)
            img_data = np.expand_dims(img_data, axis=0) # CHWD
            
            # Apply transform
            # Transform expects channel first
            img_tensor = self.transform(img_data).squeeze(0) # HWD
            img_tensor = img_tensor.permute(2, 0, 1).unsqueeze(0) # 1DHW



            if isinstance(img_tensor, list):
                img_tensor = img_tensor[0]
                
            return {
                "image": img_tensor,
                "text": sample['text'],
                "labels": torch.tensor(sample['labels']),
                "accession": sample['accession']
            }
        except ValueError:
            raise
        except Exception as e:
            print(f"Error loading {sample['image']}: {e}")
            # Fall back to a random sample if the current volume fails to load
            return self.__getitem__(random.randint(0, len(self)-1))

    def __len__(self):
        return len(self.samples)


if __name__ == "__main__":
    from torch.utils.data import DataLoader
    
    # Define paths
    data_folder = "./data/ct_rate/images"
    reports_csv = "./data/ct_rate/reports.csv"
    labels_csv = "./data/ct_rate/labels.csv"
    
    # Initialize dataset
    print("Initializing dataset...")
    try:
        dataset = CTRATEDataset(data_folder, reports_csv, labels_csv, section="train")
        print(f"Dataset length: {len(dataset)}")
        
        # Create dataloader
        dataloader = DataLoader(dataset, batch_size=2, shuffle=True, num_workers=0)
        
        # Test one batch
        for batch in dataloader:
            print("Image shape:", batch["image"].shape)
            print("Labels shape:", batch["labels"].shape)
            print("Text:", batch["text"])
            print("Accession:", batch["accession"])
            break
            
    except Exception as e:
        print(f"An error occurred: {e}") 