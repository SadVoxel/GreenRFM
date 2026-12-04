
import torch
import torch.nn.functional as F
from tqdm import tqdm
import numpy as np
from sklearn.metrics import roc_auc_score


def compute_multilabel_auc(labels, probs):
    """
    Compute per-class and macro ROC-AUC with uncertain/missing label filtering.

    Entries equal to -1 or NaN are excluded per class. Classes without both
    positive (1) and negative (0) valid observations are recorded as NaN rather
    than imputed as 0.5, and macro AUC averages over finite classes only.
    """
    labels_arr = np.asarray(labels, dtype=float)
    probs_arr = np.asarray(probs, dtype=float)

    if labels_arr.ndim != 2 or labels_arr.shape != probs_arr.shape:
        raise ValueError(
            f"Prediction shape mismatch: labels {labels_arr.shape} vs probs {probs_arr.shape}."
        )
    if not np.isfinite(probs_arr).all():
        raise ValueError("Predictions contain NaN or infinite values.")

    finite_label_mask = np.isfinite(labels_arr)
    observed_values = labels_arr[finite_label_mask]
    if observed_values.size > 0 and not np.isin(observed_values, [-1.0, 0.0, 1.0]).all():
        invalid = np.unique(observed_values[~np.isin(observed_values, [-1.0, 0.0, 1.0])])
        raise ValueError(
            f"Labels must be in {{-1, 0, 1}} (or NaN for missing); found {invalid.tolist()}."
        )

    num_classes = labels_arr.shape[1]
    per_class = np.full(num_classes, np.nan, dtype=float)
    for c in range(num_classes):
        valid = finite_label_mask[:, c] & (labels_arr[:, c] != -1.0)
        if not np.any(valid):
            continue
        y_true = labels_arr[valid, c].astype(int)
        if np.unique(y_true).size < 2:
            continue
        per_class[c] = roc_auc_score(y_true, probs_arr[valid, c])

    valid_aucs = per_class[np.isfinite(per_class)]
    macro = float(valid_aucs.mean()) if valid_aucs.size > 0 else float("nan")
    return per_class, macro


def _to_numpy_labels(value):
    if torch.is_tensor(value):
        return value.detach().cpu().numpy()
    return np.asarray(value)


class ZeroShotEvaluator:
    def __init__(self, model, dataloader, device, pathologies, tokenizer):
        self.model = model
        self.dataloader = dataloader
        self.device = device
        self.pathologies = pathologies
        self.tokenizer = tokenizer
        # Prompts from Paper
        self.prompts = {
            "p1": lambda p: (f"{p}.", f"not {p}."),
            "p2": lambda p: (f"{p}.", ""),
            "p3": lambda p: (f"There is {p}.", f"There is no {p}."),
            "p4": lambda p: (f"{p} is present.", f"{p} is not present."),
            "p5": lambda p: (f"Findings are compatible with {p}.", f"Findings are not compatible with {p}.")
        }
        
    def evaluate(self, prompt_id="p1"):
        self.model.eval()
        
        # 1. Precompute Text Embeddings for all pathologies
        # Shape: [Num_Pathologies, 2, Dim] -> [Pos, Neg]
        
        text_embeddings = [] # List of tuples (pos_emb, neg_emb)
        
        print("Encoding Prompts...")
        with torch.no_grad():
            for p in self.pathologies:
                pos_txt, neg_txt = self.prompts[prompt_id](p)
                texts = [pos_txt, neg_txt]
                inputs = self.tokenizer(
                    texts, 
                    return_tensors='pt', 
                    padding=True, 
                    truncation=True, 
                    max_length=128
                ).to(self.device)
                
                outputs = self.model(text_input=inputs, return_latents=True)
                latents = outputs['text_latents'] # [2, Dim]
                
                # NO L2 Norm (as per training)
                text_embeddings.append(latents)
                
        text_embeddings = torch.stack(text_embeddings) # [num_classes, 2, dim]
        
        # 2. Inference Loop
        all_preds = []
        all_labels = []
        
        print("Inference on Images...")
        with torch.no_grad():
            for batch in tqdm(self.dataloader):
                # Handle Image Input (Tensor vs Dict)
                if isinstance(batch, dict):
                    if 'image' in batch:
                        img_input = batch['image'].to(self.device)
                    else:
                        img_input = {k: v.to(self.device) for k, v in batch.items() if k.startswith("img_")}
                elif isinstance(batch, (list, tuple)):
                    img_input = batch[0].to(self.device)
                else:
                    img_input = batch.to(self.device)
                
                if isinstance(img_input, list):
                     img_input = [x.to(self.device) for x in img_input] if isinstance(img_input[0], torch.Tensor) else img_input

                # Labels
                if isinstance(batch, dict) and 'labels' in batch:
                    labels = _to_numpy_labels(batch['labels'])
                elif isinstance(batch, (list, tuple)) and len(batch) > 2:
                     if isinstance(batch[1], (torch.Tensor, np.ndarray)) and batch[1].shape[-1] == len(self.pathologies):
                          labels = _to_numpy_labels(batch[1])
                     elif len(batch) > 2 and isinstance(batch[2], (torch.Tensor, np.ndarray)):
                          labels = _to_numpy_labels(batch[2])
                     else:
                          raise ValueError("Could not locate label tensor in dataset batch tuple.")
                elif isinstance(batch, (list, tuple)) and len(batch) == 2:
                      labels = _to_numpy_labels(batch[1])
                else:
                    raise ValueError("Batch does not contain labels required for evaluation.")
                
                # Image Forward
                outputs = self.model(image_input=img_input, return_latents=True)
                img_latents = outputs['image_latents'] # [B, Dim]

                # Unnormalized dot product between image and positive/negative prompts
                sims = torch.einsum('bd,ctd->bct', img_latents, text_embeddings) 
                
                # Softmax over t dimension (Pos vs Neg)
                probs = F.softmax(sims, dim=2) # [B, C, 2]
                pos_probs = probs[:, :, 0] # Prob of Positive
                
                all_preds.append(pos_probs.cpu().numpy())
                all_labels.append(labels)
                
        all_preds = np.concatenate(all_preds, axis=0) # [N, C]
        all_labels = np.concatenate(all_labels, axis=0)
        
        # 3. Compute Metrics (masking -1/NaN; undefined findings remain NaN)
        aucs, mean_auc = compute_multilabel_auc(all_labels, all_preds)
        for p, auc in zip(self.pathologies, aucs):
            if np.isfinite(auc):
                print(f"{p}: {auc:.4f}")
            else:
                print(f"{p}: nan (insufficient positive/negative labels)")

        valid_count = int(np.isfinite(aucs).sum())
        print(f"Mean AUC ({valid_count}/{len(self.pathologies)} valid classes): {mean_auc:.4f}")
        return mean_auc

