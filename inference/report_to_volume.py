import numpy as np
import torch
import tqdm
import wandb
import os
import argparse
import sys

# Path handling if needed
current_dir = os.path.dirname(os.path.abspath(__file__))
root_dir = os.path.abspath(os.path.join(current_dir, ".."))
if root_dir not in sys.path:
    sys.path.append(root_dir)

def compute_topk_streaming(
    image_data,
    text_data,
    list_ks,
    batch_size=256,
    force_cpu=False,
    normalize=False,
):
    """
    Streamed top-k hit computation for report-to-volume retrieval (R@K).

    Matches the manuscript evaluation protocol using unnormalized dot products
    (`normalize=False`) and raises ValueError when any requested `k` exceeds
    the number of candidate images.
    """
    if not list_ks:
        raise ValueError("list_ks must be a non-empty sequence of positive integers.")

    ks = [int(k) for k in list_ks]
    if any(k <= 0 for k in ks):
        raise ValueError(f"All k values must be positive integers; got {ks}.")

    image_arr = np.asarray(image_data, dtype=np.float32)
    text_arr = np.asarray(text_data, dtype=np.float32)
    if image_arr.ndim != 2 or text_arr.ndim != 2:
        raise ValueError(
            f"Expected 2D feature matrices, got image {image_arr.shape} and text {text_arr.shape}."
        )
    if image_arr.shape[1] != text_arr.shape[1]:
        raise ValueError(
            f"Embedding dimension mismatch: image {image_arr.shape[1]} vs text {text_arr.shape[1]}."
        )

    num_images = image_arr.shape[0]
    total = text_arr.shape[0]
    if total == 0 or num_images == 0:
        raise ValueError("image_data and text_data must be non-empty.")

    max_k = max(ks)
    if max_k > num_images:
        raise ValueError(
            f"Requested k={max_k} is larger than available images ({num_images}). "
            f"Pass smaller k values (<= {num_images})."
        )

    device = torch.device("cpu") if force_cpu else torch.device("cuda" if torch.cuda.is_available() else "cpu")

    image_tensor = torch.from_numpy(image_arr)
    text_tensor = torch.from_numpy(text_arr)

    # Default protocol uses unnormalized dot products (no L2 normalization),
    # matching the unnormalized alignment objective and manuscript benchmarks.
    if normalize:
        image_tensor = torch.nn.functional.normalize(image_tensor, p=2, dim=1)
        text_tensor = torch.nn.functional.normalize(text_tensor, p=2, dim=1)

    if device.type != "cpu":
        try:
            image_tensor = image_tensor.to(device)
        except RuntimeError:
            print("GPU OOM for Image Tensor, falling back to CPU.")
            device = torch.device("cpu")

    clip_counts = {k: 0 for k in ks}

    with torch.no_grad():
        for start in tqdm.tqdm(range(0, total, batch_size), desc="Evaluating Batches"):
            end = min(start + batch_size, total)
            text_batch = text_tensor[start:end].to(device)

            # Similarity Matrix [Batch, N_images] via unnormalized dot product
            sims = text_batch @ image_tensor.T
            topk_indices = torch.topk(sims, k=max_k, dim=1).indices
            target = torch.arange(start, end, device=device).unsqueeze(1)

            for k in ks:
                clip_counts[k] += (topk_indices[:, :k] == target).any(dim=1).sum().item()

            del text_batch, sims, topk_indices
            if device.type == "cuda":
                torch.cuda.empty_cache()

    clip_hits = {k: clip_counts[k] / total for k in ks}
    rand_hits = {k: k / num_images for k in ks}

    return clip_hits, rand_hits


def run_retrieval_eval(
    feature_dir,
    use_wandb=False,
    project_name="GreenRFM_Retrieval",
    list_ks=(1, 5, 10, 50, 100),
    normalize=False,
):
    """
    Scans feature directory for ckpt folders and evaluates retrieval.
    Expected structure: feature_dir/ckpt_X/image_latents.npz, text_latents.npz
    """
    if not os.path.exists(feature_dir):
        print(f"Feature directory not found: {feature_dir}")
        return

    subdirs = sorted([d for d in os.listdir(feature_dir) if os.path.isdir(os.path.join(feature_dir, d))])
    
    # Sort by ckpt number if possible
    def extract_step(name):
        if name.startswith("ckpt_"):
            try:
                return int(name.split("_")[1])
            except ValueError:
                return 0
        return 0
        
    subdirs.sort(key=extract_step)

    print(f"Found {len(subdirs)} checkpoints to evaluate in {feature_dir}")

    requested_ks = [int(k) for k in list_ks]

    for subdir in subdirs:
        step = extract_step(subdir)
        ckpt_path = os.path.join(feature_dir, subdir)
        
        img_path = os.path.join(ckpt_path, "image_latents.npz")
        txt_path = os.path.join(ckpt_path, "text_latents.npz")
        
        if not (os.path.exists(img_path) and os.path.exists(txt_path)):
            continue
            
        print(f"\nEvaluating {subdir}...")
        
        try:
            image_data = np.load(img_path)["data"]
            text_data = np.load(txt_path)["data"]
        except Exception as e:
            print(f"Error loading data: {e}")
            continue
            
        if image_data.shape[0] != text_data.shape[0]:
            print(f"Mismatch shapes: Img {image_data.shape}, Txt {text_data.shape}. Truncating to min.")
            min_len = min(image_data.shape[0], text_data.shape[0])
            image_data = image_data[:min_len]
            text_data = text_data[:min_len]

        num_samples = image_data.shape[0]
        print(f"N samples: {num_samples}")

        eval_ks = [k for k in requested_ks if k <= num_samples]
        skipped_ks = [k for k in requested_ks if k > num_samples]
        if skipped_ks:
            print(f"Skipping K={skipped_ks} because N={num_samples} is smaller than K.")
        if not eval_ks:
            raise ValueError(
                f"No requested K in {requested_ks} is <= available samples ({num_samples})."
            )
        
        clip_hits, rand_hits = compute_topk_streaming(
            image_data,
            text_data,
            eval_ks,
            batch_size=256,
            normalize=normalize,
        )
        
        results_txt = []
        for k in eval_ks:
            acc = clip_hits[k]
            rand = rand_hits[k]
            line = f"K={k}: Acc={acc:.4f} (Rand={rand:.4f})"
            results_txt.append(line)
            print(line)

        with open(os.path.join(ckpt_path, "retrieval_results.txt"), "w") as f:
            f.write("\n".join(results_txt))
            
        if use_wandb:
            if wandb.run is None:
                wandb.init(project=project_name, name=os.path.basename(feature_dir), reinit=True)
            
            metrics = {f"R@{k}": clip_hits[k] for k in eval_ks}
            wandb.log(metrics, step=step)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--feature_dir", type=str, required=False, 
                        help="Directory containing output from infer_feature.py (e.g. features/ct_rate)")
    parser.add_argument("--ks", type=int, nargs="+", default=[1, 5, 10, 50, 100],
                        help="Recall@K cutoffs to evaluate (must be <= N samples)")
    parser.add_argument("--normalize", action="store_true",
                        help="Apply L2 normalization before scoring (default: unnormalized dot product)")
    parser.add_argument("--wandb", action="store_true", help="Enable WandB logging")
    parser.add_argument("--project", type=str, default="GreenRFM_Retrieval_Eval")
    
    args = parser.parse_args()

    if not args.feature_dir:
        default_path = "./feature_outputs/sup_for_retrieval"
        print(f"No feature_dir provided. Testing with default: {default_path}")
        if os.path.exists(default_path):
            args.feature_dir = default_path
        else:
            print("Default path does not exist. Creating dummy data for logic verification.")
            os.makedirs("dummy_features/ckpt_100", exist_ok=True)
            N = 100
            D = 768
            np.savez_compressed("dummy_features/ckpt_100/image_latents.npz", data=np.random.randn(N, D))
            np.savez_compressed("dummy_features/ckpt_100/text_latents.npz", data=np.random.randn(N, D))
            args.feature_dir = "dummy_features"

    if args.feature_dir:
        run_retrieval_eval(
            args.feature_dir,
            use_wandb=args.wandb,
            project_name=args.project,
            list_ks=args.ks,
            normalize=args.normalize,
        )
