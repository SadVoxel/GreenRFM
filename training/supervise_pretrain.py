
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
import wandb
import torchvision.models.video as models
from transformers import BertModel, BertTokenizer
import numpy as np


def masked_bce_with_logits(logits, labels):
    """
    Masked binary cross-entropy loss excluding uncertain or unmentioned labels (-1).
    """
    valid_mask = (labels != -1).float()
    targets = torch.where(valid_mask.bool(), labels, torch.zeros_like(labels))
    loss_raw = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    valid_count = valid_mask.sum()
    if valid_count > 0:
        return (loss_raw * valid_mask).sum() / valid_count
    return loss_raw.sum() * 0.0


def _extract_text_batch_and_labels(batch, tokenizer, max_length, device):
    """
    Extract tokenized text inputs and label tensor from either a dict or tuple batch.
    Supports pre-tokenized `text_input` dicts as well as raw report strings (`text`/`report`).
    """
    if isinstance(batch, dict):
        labels = batch["labels"].float().to(device)
        if "text_input" in batch and batch["text_input"] is not None:
            text_inputs = {k: v.to(device) for k, v in batch["text_input"].items()}
            return text_inputs, labels

        raw_texts = batch.get("text", batch.get("report"))
        if raw_texts is None:
            raise KeyError("Text batch dict must contain 'text_input', 'text', or 'report'.")
    elif isinstance(batch, (list, tuple)):
        if len(batch) >= 3 and isinstance(batch[1], (list, tuple, str)):
            # (image, text, labels, ...) layout used by AHChest / AHAbd datasets
            raw_texts = batch[1]
            labels = batch[2].float().to(device)
        elif len(batch) >= 2 and isinstance(batch[0], (list, tuple, str)):
            # (reports, labels, ...) layout used by standalone report datasets
            raw_texts = batch[0]
            labels = batch[1].float().to(device)
        else:
            raise ValueError(
                "Unsupported tuple batch format for text training. "
                "Expected (image, text, labels, ...) or (text, labels, ...)."
            )
    else:
        raise TypeError(f"Unsupported batch type for text training: {type(batch)}")

    if isinstance(raw_texts, str):
        texts = [raw_texts]
    else:
        texts = ["" if t is None else str(t) for t in raw_texts]

    text_inputs = tokenizer(
        texts,
        return_tensors="pt",
        padding="max_length",
        truncation=True,
        max_length=max_length,
    ).to(device)
    return text_inputs, labels


def run_supervised_training(
    mode, # "image" or "text"
    train_loader,
    val_loader,
    config,
):
    """
    Stage 1: Unimodal supervised pre-training using LLM-distilled diagnostic labels
    with masked binary cross-entropy (no auxiliary segmentation masks).
    """
    if mode not in ("image", "text"):
        raise ValueError(f"Unsupported mode '{mode}'. Expected 'image' or 'text'.")

    # 1. Setup Device & Logging
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    save_dir = config.get("save_dir", "./checkpoints")
    os.makedirs(save_dir, exist_ok=True)
    
    wandb.init(project=f"GreenRFM_Supervised_{mode}", config=config)

    # 2. Initialize Model
    num_classes = config.get("num_classes", 18)
    lr = config.get("lr", 1e-4)
    tokenizer = None
    max_length = config.get("max_length", config.get("token_length", 128))
    
    if mode == "image":
        print(f"Initializing Image Encoder (3D ResNet-18)... Lite={config.get('lite_version', False)}")
        encoder = models.r3d_18(pretrained=True)
        # Stem stride: (4, 4, 4) for GreenRFM-L, (2, 2, 2) for GreenRFM
        if config.get("lite_version", False):
             encoder.stem[0] = nn.Conv3d(1, 64, kernel_size=(4, 4, 4), stride=(4, 4, 4), padding=(0, 0, 0), bias=False)
        else:
             encoder.stem[0] = nn.Conv3d(1, 64, kernel_size=(2, 2, 2), stride=(2, 2, 2), padding=(0, 0, 0), bias=False)
        
        encoder.avgpool = nn.AdaptiveAvgPool3d(1)
        encoder.fc = nn.Identity()
        embed_dim = 512
        
    elif mode == "text":
        bert_name = config.get("bert_name", "microsoft/BiomedVLP-CXR-BERT-specialized")
        print(f"Initializing Text Encoder ({bert_name})...")
        encoder = BertModel.from_pretrained(bert_name, trust_remote_code=True)
        tokenizer = config.get("tokenizer") or BertTokenizer.from_pretrained(
            bert_name, do_lower_case=True
        )
        embed_dim = 768
    
    encoder = encoder.to(device)
    
    # 3. Diagnostic Classification Head
    classifier = nn.Linear(embed_dim, num_classes).to(device)
    
    # Optimizer
    optimizer = torch.optim.AdamW(
        list(encoder.parameters()) + list(classifier.parameters()), 
        lr=lr,
        weight_decay=config.get("wd", 1e-4)
    )
    
    # Scheduler
    num_batches = len(train_loader)
    epochs = config.get("epochs", 20)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, epochs * num_batches), eta_min=1e-6
    )
    
    print(f"Start training for {epochs} epochs on {device}...")

    # ================= Training Loop =================
    for epoch in range(epochs):
        encoder.train()
        classifier.train()
        
        iter_bar = tqdm(enumerate(train_loader), total=num_batches, desc=f"Epoch {epoch+1}/{epochs} [{mode}]")
        
        for i, batch in iter_bar:
            if mode == "image":
                 if isinstance(batch, dict):
                     inputs = batch['image'].to(device)
                     labels = batch['labels'].float().to(device)
                 else:
                     inputs, _, labels, _ = batch
                     inputs = inputs.to(device)
                     labels = labels.float().to(device)
                     
                 map_feats = encoder(inputs)
                 if map_feats.dim() == 5:
                    feats = F.adaptive_avg_pool3d(map_feats, (1, 1, 1)).flatten(1)
                 else:
                    feats = map_feats.flatten(1)
                    
            else:
                 text_inputs, labels = _extract_text_batch_and_labels(
                     batch, tokenizer=tokenizer, max_length=max_length, device=device
                 )
                 outputs = encoder(**text_inputs)
                 feats = outputs.last_hidden_state[:, 0, :] # [CLS]
            
            logits = classifier(feats)
            loss = masked_bce_with_logits(logits, labels)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()
            
            wandb.log({"train_loss": loss.item()})
            iter_bar.set_postfix({"loss": f"{loss.item():.4f}"})

        # ================= Save Checkpoint =================
        path = os.path.join(save_dir, f"checkpoint_epoch_{epoch+1}.pt")
        state = {
            'encoder': encoder.state_dict(),
            'classifier': classifier.state_dict(),
            'optimizer': optimizer.state_dict(),
            'epoch': epoch
        }
        torch.save(state, path)
        print(f"Epoch {epoch+1} finished. Saved: {path}")
            
    print("Training finished.")

if __name__ == "__main__":
    # Example Configuration for Supervised Pretraining
    config = {
        "mode": "image", # "image" or "text"
        "save_dir": "./checkpoints/sup_pretrain_ctrate",
        "num_classes": 18,
        "bert_name": "microsoft/BiomedVLP-CXR-BERT-specialized",
        "max_length": 128,
        "lr": 1e-4,
        "epochs": 5,
        "batch_size": 10,
        "lite_version": False, # Use standard ResNet3D stem 
        
        # Dataset Config
        "dataset": "ct_rate",
        "data_folder": "./data/ct_rate/images",
        "reports_csv": "./data/ct_rate/reports.csv",
        "labels_csv": "./data/ct_rate/labels.csv",
    }
    
    try:
        import sys
        import os
        # Ensure we can import from parent directory if running directly
        sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
        from data.ct_rate import CTRATEDataset
    except ImportError:
        print("Could not import data.ct_rate. Run from the GreenRFM root directory.")
        exit(1)
        
    print(f"Running Supervised Training in mode: {config['mode']} on CT-RATE")
    
    # Dataset Loader Logic (Example for CT-RATE)
    full_dataset = CTRATEDataset(
        data_folder=config["data_folder"],
        reports_csv=config["reports_csv"],
        labels_csv=config["labels_csv"],
        section="train"
    )
    
    # Update num_classes dynamically based on dataset
    if len(full_dataset) > 0:
        sample = full_dataset[0]
        config["num_classes"] = len(sample['labels'])
        print(f"Detected Number of Classes: {config['num_classes']}")
    
    # Simple split
    train_size = int(0.9 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_subset, val_subset = torch.utils.data.random_split(full_dataset, [train_size, val_size])
    
    train_loader = DataLoader(train_subset, batch_size=config["batch_size"], shuffle=True, num_workers=4)
    val_loader = DataLoader(val_subset, batch_size=config["batch_size"], shuffle=False, num_workers=4)
    
    run_supervised_training(
        mode=config["mode"],
        train_loader=train_loader,
        val_loader=val_loader,
        config=config
    )
