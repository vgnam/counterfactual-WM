"""Frozen pretrained image encoders (paper App. B.2) and frame encoding.

Each encoder is a JSON spec in ``experiments/configs/encoders``: the checkpoint (hub repository and pinned revision),
its pooling, input size and pixel normalization, and the SHA-256 of the loaded weights, which ``load`` enforces.
``native`` pooling is the checkpoint's own pooled output (the CLS token for MAE and DINOv2); ``patch_mean`` averages
the patch tokens (SigLIP 2 has no CLS token); ``video_clip`` (V-JEPA 2) encodes each frame as a repeated-frame clip
and averages its tokens. Frames are resized to the encoder input with bilinear interpolation, without cropping.
"""
import json
from pathlib import Path

import numpy as np
import stable_pretraining as spt
import torch
import torch.nn.functional as F

from cwm import io

SPECS = Path(__file__).resolve().parents[1] / "experiments" / "configs" / "encoders"


def spec(name):
    return json.loads((SPECS / f"{name}.json").read_text())


def download(name):
    """Fetch the pinned checkpoint (configuration and safetensors weights) into the Hugging Face cache; returns the
    local snapshot directory."""
    from huggingface_hub import snapshot_download
    s = spec(name)
    return Path(snapshot_download(s["hub"], revision=s["revision"], allow_patterns=["*.json", "*.safetensors"]))


def load(name, device="cuda"):
    """The frozen encoder ``name`` in eval mode, with its weights checked against the spec."""
    s = spec(name)
    path = download(name)
    if s["pool"] == "video_clip":
        backbone = spt.backbone.utils.from_huggingface(str(path), pretrained=True)
    else:
        backbone = spt.backbone.from_timm(s["model"], pretrained=True, num_classes=0, img_size=s["size"],
                                          dynamic_img_size=True,
                                          pretrained_cfg_overlay=dict(file=str(path / "model.safetensors")))
    encoder = spt.backbone.EvalOnly(backbone).to(device)
    digest = io.state_sha256(encoder.backbone)
    if digest != s["state_sha256"]:
        raise ValueError(f"{name}: loaded weights {digest} differ from the pinned checkpoint")
    encoder.spec = s
    return encoder


@torch.no_grad()
def features(encoder, images):
    """Pooled features of normalized images (B, 3, H, W)."""
    s = encoder.spec
    if images.shape[-1] != s["size"] or images.shape[-2] != s["size"]:
        images = F.interpolate(images, size=(s["size"], s["size"]), mode="bilinear", align_corners=False)
    if s["pool"] == "native":
        return encoder(images)
    if s["pool"] == "patch_mean":
        tokens = encoder.backbone.forward_features(images)[:, encoder.backbone.num_prefix_tokens:]
        side = int(round(tokens.shape[1] ** .5))
        return F.adaptive_avg_pool2d(tokens.transpose(1, 2).reshape(len(tokens), -1, side, side), 1).flatten(1)
    clip = images[:, None].expand(-1, 2, -1, -1, -1)      # V-JEPA 2 embeds two-frame tubelets
    return encoder(pixel_values_videos=clip, skip_predictor=True).last_hidden_state.mean(1)


@torch.no_grad()
def encode(encoder, frames, batch_size=64):
    """Encode uint8 RGB frames (N, H, W, 3), e.g. a memory-mapped array, into float16 features (N, d)."""
    device = next(encoder.parameters()).device
    s = encoder.spec
    mean = torch.tensor(s["mean"], device=device).view(1, 3, 1, 1)
    std = torch.tensor(s["std"], device=device).view(1, 3, 1, 1)
    out = []
    for i in range(0, len(frames), batch_size):
        x = torch.as_tensor(np.ascontiguousarray(frames[i:i + batch_size]), device=device).permute(0, 3, 1, 2)
        out.append(features(encoder, (x.float() / 255 - mean) / std).half().cpu())
    return torch.cat(out)
