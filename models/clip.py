
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models.video as models
from transformers import BertModel
import numpy as np

class CTCLIP(nn.Module):
    """
    3D vision-language model pairing a 3D ResNet-18 image encoder and CXR-BERT
    text encoder with a shared latent space and optional diagnostic classifier.
    """
    def __init__(
        self,
        dim_text=768,
        dim_image=512,
        dim_latent=768,
        num_classes=18,
        text_encoder_name="microsoft/BiomedVLP-CXR-BERT-specialized",
        lite_version=False, 
        use_shared_classifier=True,
        image_encoder=None
    ):
        super().__init__()
        
        self.dim_text = dim_text
        self.dim_image = dim_image
        self.dim_latent = dim_latent
        self.use_shared_classifier = use_shared_classifier
        
        # 1. Text Encoder (CXR-BERT)
        self.text_encoder = BertModel.from_pretrained(text_encoder_name, local_files_only=False)
        
        # 2. Vision Encoder
        if image_encoder is not None:
            self.image_encoder = image_encoder
        else:
            # Default: 3D ResNet-18
            self.image_encoder = models.r3d_18(pretrained=True)
            
            # Stem convolution stride: (4, 4, 4) for GreenRFM-L, (2, 2, 2) for GreenRFM
            if lite_version:
                self.image_encoder.stem[0] = nn.Conv3d(
                    1, 64, kernel_size=(4, 4, 4), stride=(4, 4, 4), padding=(0, 0, 0), bias=False
                )
            else:
                self.image_encoder.stem[0] = nn.Conv3d(
                    1, 64, kernel_size=(2, 2, 2), stride=(2, 2, 2), padding=(0, 0, 0), bias=False
                )
            
            # Global average pooling to produce [B, 512] volume features
            self.image_encoder.avgpool = nn.AdaptiveAvgPool3d(1)
            self.image_encoder.fc = nn.Identity()
        
        # 3. Linear projections to shared latent space
        self.to_text_latent = nn.Linear(dim_text, dim_latent, bias=False)
        self.to_visual_latent = nn.Linear(dim_image, dim_latent, bias=False)
        
        # 4. Shared diagnostic classifier (used during alignment training)
        if self.use_shared_classifier:
            self.classifier = nn.Linear(dim_latent, num_classes)
            
        # Retained for optional scaled-logit compatibility; default alignment uses unscaled dot products
        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))

    @staticmethod
    def remap_checkpoint_state_dict(checkpoint):
        """
        Normalize checkpoint keys to match CTCLIP module names.

        Supports both native CTCLIP checkpoints (`image_encoder.*`, `text_encoder.*`)
        and released alignment checkpoints (`visual_transformer.*`, `text_transformer.*`).
        """
        if isinstance(checkpoint, dict):
            for wrapper_key in ("model_state_dict", "model", "state_dict"):
                if wrapper_key in checkpoint and isinstance(checkpoint[wrapper_key], dict):
                    checkpoint = checkpoint[wrapper_key]
                    break

        mapped = {}
        ignored_extra = []
        for raw_key, value in checkpoint.items():
            key = raw_key[len("module."):] if raw_key.startswith("module.") else raw_key
            if key.startswith("visual_transformer."):
                key = "image_encoder." + key[len("visual_transformer."):]
            elif key.startswith("text_transformer."):
                key = "text_encoder." + key[len("text_transformer."):]
            elif key in ("to_text_latent_extra.weight", "to_visual_latent_extra.weight"):
                ignored_extra.append(key)
                continue
            mapped[key] = value
        return mapped, ignored_extra

    def load_pretrained(self, ckpt_path, map_location="cpu", strict_backbone=True):
        """
        Load a pretrained checkpoint with automatic key remapping and backbone verification.
        """
        checkpoint = torch.load(ckpt_path, map_location=map_location)
        mapped_state, ignored_extra = self.remap_checkpoint_state_dict(checkpoint)
        model_keys = set(self.state_dict().keys())

        # Drop classifier weights when loading an alignment checkpoint into a different head size
        incompatible_classifier = []
        for cls_key in ("classifier.weight", "classifier.bias"):
            if cls_key in mapped_state and cls_key in model_keys:
                if mapped_state[cls_key].shape != self.state_dict()[cls_key].shape:
                    mapped_state.pop(cls_key)
                    incompatible_classifier.append(cls_key)

        msg = self.load_state_dict(mapped_state, strict=False)

        allowed_missing = {
            "classifier.weight",
            "classifier.bias",
            "logit_scale",
            "text_encoder.embeddings.position_ids",
        }
        missing_backbone = [k for k in msg.missing_keys if k not in allowed_missing]
        matched_count = len(set(mapped_state.keys()) & model_keys)

        if strict_backbone and (matched_count == 0 or missing_backbone):
            raise RuntimeError(
                f"Checkpoint loading failed for '{ckpt_path}': "
                f"matched={matched_count}, missing_backbone={missing_backbone[:10]}"
            )

        return {
            "loaded_keys": matched_count,
            "missing_keys": list(msg.missing_keys),
            "unexpected_keys": list(msg.unexpected_keys),
            "ignored_extra_keys": ignored_extra + incompatible_classifier,
        }


    def forward(self, text_input=None, image_input=None, return_latents=False):
        """
        Forward pass handling image, text, or both.
        """
        img_latents = None
        txt_latents = None
        img_logits = None
        txt_logits = None
        
        # --- Image Forward ---
        if image_input is not None:
            features_map = self.image_encoder(image_input)
            if features_map.dim() == 5:
                features = F.adaptive_avg_pool3d(features_map, (1, 1, 1)).flatten(1)
            else:
                features = features_map.flatten(1)
                
            img_latents = self.to_visual_latent(features)
            
            if self.use_shared_classifier:
                img_logits = self.classifier(img_latents)

        # --- Text Forward ---
        if text_input is not None:
            output = self.text_encoder(**text_input)
            cls_token = output.last_hidden_state[:, 0, :]
            txt_latents = self.to_text_latent(cls_token)
            
            if self.use_shared_classifier:
                txt_logits = self.classifier(txt_latents)
                
        if return_latents:
            return {
                "image_latents": img_latents,
                "text_latents": txt_latents,
                "image_cls_logits": img_logits,
                "text_cls_logits": txt_logits,
                "logit_scale": self.logit_scale.exp()
            }
            
        if img_latents is not None and txt_latents is not None:
             return img_latents, txt_latents
        elif img_latents is not None:
             return img_latents
        else:
             return txt_latents

if __name__ == "__main__":
    import torch
    
    # 1. Initialize Model
    print("--- Testing CTCLIP ---")
    model = CTCLIP(
        dim_text=768, 
        dim_image=512, 
        dim_latent=512, 
        num_classes=18, 
        lite_version=True
    ).cuda()
    
    # 2. Dummy Inputs
    B = 2
    # Image: [B, 1, D, H, W] -> 1 channel 3D volume
    dummy_image = torch.randn(B, 1, 96, 192, 192).cuda()
    
    # Text: dict mimicking BERT tokenizer output
    # Input IDs: [B, L]
    dummy_text = {
        "input_ids": torch.randint(0, 30000, (B, 128)).cuda(),
        "attention_mask": torch.ones(B, 128).cuda(),
        "token_type_ids": torch.zeros(B, 128).long().cuda()
    }
    
    # 3. Forward Pass
    try:
        outputs = model(text_input=dummy_text, image_input=dummy_image, return_latents=True)
        
        print("Model forward successful.")
        print(f"Image Latents: {outputs['image_latents'].shape}")
        print(f"Text Latents: {outputs['text_latents'].shape}")
        print(f"Image Logits: {outputs['image_cls_logits'].shape}")
        print(f"Text Logits: {outputs['text_cls_logits'].shape}")
        print(f"Logit Scale: {outputs['logit_scale']}")
        
    except Exception as e:
        print(f"Error during CTCLIP forward: {e}")
        import traceback
        traceback.print_exc()

