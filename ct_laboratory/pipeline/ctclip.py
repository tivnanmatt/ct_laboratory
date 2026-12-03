"""CT-CLIP zero-shot classification of the 18 CT-RATE findings (model: Hamamci et al., CT-CLIP v2 checkpoint).

Preprocessing follows the official scripts/data_inference_nii.py (clip to [-1000, 1000] HU, resample to 0.75 x 0.75 x 1.5 mm,
centre crop / pad to 480 x 480 x 240, divide by 1000) without the CSV slope / intercept rescale: the inputs here are already HU.
The image is encoded once and compared with the cached "<finding> is present." / "<finding> is not present." prompt latents;
P(finding) = softmax over the two logits.
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import time
import warnings

import numpy as np
import torch
import torch.nn.functional as F

def _add_repo():
    """CT-CLIP's own code (github.com/ibrahimethemhamamci/CT-CLIP) is not pip-installable: point CTCLIP_REPO at a clone."""
    repo = os.environ.get("CTCLIP_REPO", "/opt/CT-CLIP")
    for _p in (os.path.join(repo, "transformer_maskgit"), os.path.join(repo, "CT_CLIP")):
        if _p not in sys.path:
            sys.path.insert(0, _p)


DEFAULT_CHECKPOINT = "/app/inputs/CT-CLIP_v2.pt"
TEXT_MODEL = "microsoft/BiomedVLP-CXR-BERT-specialized"

# exact list and order from scripts/zero_shot.py (== label CSV column order)
PATHOLOGIES = ['Medical material', 'Arterial wall calcification', 'Cardiomegaly', 'Pericardial effusion',
               'Coronary artery wall calcification', 'Hiatal hernia', 'Lymphadenopathy', 'Emphysema',
               'Atelectasis', 'Lung nodule', 'Lung opacity', 'Pulmonary fibrotic sequela', 'Pleural effusion',
               'Mosaic attenuation pattern', 'Peribronchial thickening', 'Consolidation', 'Bronchiectasis',
               'Interlobular septal thickening']

TARGET_SPACING_XYZ = (0.75, 0.75, 1.5)
TARGET_SHAPE_XYZ = (480, 480, 240)
HU_MIN, HU_MAX = -1000, 1000


def prompts_for(pathology: str):
    """Exact prompt pair of scripts/zero_shot.py."""
    return [f"{pathology} is present.", f"{pathology} is not present."]


# --------------------------------------------------------------------------------------
# preprocessing
# --------------------------------------------------------------------------------------
def preprocess(volume_hu, spacing_xyz_mm, return_info: bool = False):
    """HU volume [X, Y, Z] + spacing (sx, sy, sz) mm -> float32 tensor [1, 1, 240, 480, 480] (CPU).

    Same operations, order and dtypes as data_inference_nii.nii_img_to_tensor, minus the
    slope/intercept rescale (deviation D1).
    """
    if isinstance(volume_hu, torch.Tensor):
        volume_hu = volume_hu.detach().cpu().numpy()
    img_data = np.asarray(volume_hu, dtype=np.float64)          # get_fdata() dtype
    if img_data.ndim != 3:
        raise ValueError(f"expected a 3D [X, Y, Z] volume, got shape {img_data.shape}")
    sx, sy, sz = (float(s) for s in spacing_xyz_mm)
    tx, ty, tz = TARGET_SPACING_XYZ

    current = (sz, sx, sy)
    target = (tz, tx, ty)

    img_data = np.clip(img_data, HU_MIN, HU_MAX)
    img_data = img_data.transpose(2, 0, 1)                       # [Z, X, Y]
    tensor = torch.tensor(img_data).unsqueeze(0).unsqueeze(0)

    # resize_array()
    original_shape = tensor.shape[2:]
    scaling_factors = [current[i] / target[i] for i in range(3)]
    new_shape = [int(original_shape[i] * scaling_factors[i]) for i in range(3)]
    img_data = F.interpolate(tensor, size=new_shape, mode='trilinear', align_corners=False).cpu().numpy()
    img_data = img_data[0][0]
    img_data = np.transpose(img_data, (1, 2, 0))                 # [X, Y, Z]
    resampled_shape = tuple(img_data.shape)

    img_data = (img_data / 1000).astype(np.float32)
    tensor = torch.tensor(img_data)

    h, w, d = tensor.shape
    dh, dw, dd = TARGET_SHAPE_XYZ
    h_start = max((h - dh) // 2, 0)
    h_end = min(h_start + dh, h)
    w_start = max((w - dw) // 2, 0)
    w_end = min(w_start + dw, w)
    d_start = max((d - dd) // 2, 0)
    d_end = min(d_start + dd, d)
    tensor = tensor[h_start:h_end, w_start:w_end, d_start:d_end]

    pad_h_before = (dh - tensor.size(0)) // 2
    pad_h_after = dh - tensor.size(0) - pad_h_before
    pad_w_before = (dw - tensor.size(1)) // 2
    pad_w_after = dw - tensor.size(1) - pad_w_before
    pad_d_before = (dd - tensor.size(2)) // 2
    pad_d_after = dd - tensor.size(2) - pad_d_before
    tensor = F.pad(tensor, (pad_d_before, pad_d_after, pad_w_before, pad_w_after,
                            pad_h_before, pad_h_after), value=-1)

    tensor = tensor.permute(2, 0, 1)                             # [Z, X, Y]
    tensor = tensor.unsqueeze(0).unsqueeze(0).contiguous()       # dataset [1,...] + batch dim
    if return_info:
        return tensor, {"resampled_shape": list(resampled_shape)}
    return tensor


def load_nifti_hu(path):
    """Return (array [X, Y, Z] exactly as stored, float64 via get_fdata(); spacing (sx, sy, sz) from header).

    Does NOT apply any CSV RescaleSlope/RescaleIntercept (deviation D1). Warns if the header
    itself carries a non-identity scaling (get_fdata applies it, as in the official loader).
    """
    import nibabel as nib
    nii = nib.load(str(path))
    slope, inter = nii.header.get_slope_inter()
    if not ((slope is None or slope == 1) and (inter is None or inter == 0)):
        warnings.warn(f"{path}: NIfTI header slope/intercept = {slope}/{inter} (applied by nibabel)")
    data = nii.get_fdata()
    spacing = tuple(float(z) for z in nii.header.get_zooms()[:3])
    return data, spacing


# --------------------------------------------------------------------------------------
# model
# --------------------------------------------------------------------------------------
class CTClipZeroShot:
    """Holds the CT-CLIP model, the tokenizer and the cached prompt latents."""

    def __init__(self, clip, tokenizer, device, load_report):
        self.clip = clip
        self.tokenizer = tokenizer
        self.device = torch.device(device)
        self.load_report = load_report
        self.text_latents = self._encode_prompts()               # [18, 2, 512], l2-normalised

    def _tokenize(self, text):
        return self.tokenizer(text, return_tensors="pt", padding="max_length", truncation=True,
                              max_length=512).to(self.device)

    @torch.no_grad()
    def _encode_prompts(self):
        from ct_clip.ct_clip import l2norm
        out = []
        for pathology in PATHOLOGIES:
            tok = self._tokenize(prompts_for(pathology))
            enc_text = self.clip.text_transformer(tok.input_ids, attention_mask=tok.attention_mask)[0]
            out.append(l2norm(self.clip.to_text_latent(enc_text[:, 0, :])))
        return torch.stack(out)

    @torch.no_grad()
    def logits(self, image, official_forward: bool = False):
        """image: [1, 1, 240, 480, 480] float32 -> tensor [18, 2] of (present, not present) logits."""
        from ct_clip.ct_clip import l2norm
        image = image.to(self.device)
        if official_forward:
            rows = []
            for pathology in PATHOLOGIES:
                tok = self._tokenize(prompts_for(pathology))
                with contextlib.redirect_stdout(io.StringIO()):
                    rows.append(self.clip(tok, image, device=self.device))
            return torch.stack(rows).float().cpu()
        # same maths as CTCLIP.forward, image encoded once (deviation D3)
        enc_image = self.clip.visual_transformer(image, return_encoded_tokens=True)
        enc_image = torch.mean(enc_image, dim=1)
        enc_image = enc_image.view(enc_image.shape[0], -1)
        image_latents = l2norm(self.clip.to_visual_latent(enc_image))      # [1, 512]
        temp = self.clip.temperature.exp()
        return (torch.einsum('p t d, d -> p t', self.text_latents, image_latents[0]) * temp).float().cpu()


def build_model():
    """Model construction copied from scripts/run_zero_shot.py."""
    _add_repo()
    from transformer_maskgit import CTViT
    from transformers import BertTokenizer, BertModel
    from ct_clip import CTCLIP

    tokenizer = BertTokenizer.from_pretrained(TEXT_MODEL, do_lower_case=True)
    text_encoder = BertModel.from_pretrained(TEXT_MODEL)
    text_encoder.resize_token_embeddings(len(tokenizer))

    image_encoder = CTViT(
        dim=512, codebook_size=8192, image_size=480, patch_size=20, temporal_patch_size=10,
        spatial_depth=4, temporal_depth=4, dim_head=32, heads=8)

    clip = CTCLIP(
        image_encoder=image_encoder, text_encoder=text_encoder, dim_image=294912, dim_text=768,
        dim_latent=512, extra_latent_projection=False, use_mlm=False,
        downsample_image_embeds=False, use_all_token_embeds=False)
    return clip, tokenizer


def load_model(device="cuda:0", checkpoint: str = DEFAULT_CHECKPOINT, strict: bool = True) -> CTClipZeroShot:
    """Build CT-CLIP, load the checkpoint (strict by default), return an eval-mode wrapper.

    The CTViT forward hard-codes torch.device('cuda') internally, so a CUDA device is required.
    """
    device = torch.device(device)
    if device.type != "cuda":
        raise ValueError("CT-CLIP (CTViT) needs a CUDA device")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        clip, tokenizer = build_model()
        pt = torch.load(str(checkpoint), map_location="cpu")
    pt.pop("text_transformer.embeddings.position_ids", None) if "text_transformer.embeddings.position_ids" not in clip.state_dict() else None   # a fixed arange buffer that newer transformers versions no longer store
    model_keys = set(clip.state_dict().keys())
    report = {
        "checkpoint": str(checkpoint),
        "n_checkpoint_keys": len(pt),
        "n_model_keys": len(model_keys),
        "missing_keys": sorted(model_keys - set(pt.keys())),
        "unexpected_keys": sorted(set(pt.keys()) - model_keys),
        "strict": bool(strict),
    }
    clip.load_state_dict(pt, strict=strict)
    del pt
    clip.to(device).eval()
    return CTClipZeroShot(clip, tokenizer, device, report)


_DEFAULT_MODEL = None


def _get_model(model, device="cuda:0"):
    global _DEFAULT_MODEL
    if model is not None:
        return model
    if _DEFAULT_MODEL is None:
        _DEFAULT_MODEL = load_model(device)
    return _DEFAULT_MODEL


def predict(volume_hu, spacing_xyz_mm, model: CTClipZeroShot | None = None,
            official_forward: bool = False) -> dict:
    """Zero-shot probabilities for the 18 CT-RATE abnormalities.

    volume_hu      : numpy array or torch tensor, HU, NIfTI data-array axis order [X, Y, Z],
                     same orientation as the CT-RATE NIfTI arrays (no flips are applied).
    spacing_xyz_mm : (sx, sy, sz) voxel spacing in mm.
    model          : object from load_model(); if None a module-level model on cuda:0 is
                     created on first use and reused.
    """
    model = _get_model(model)
    t0 = time.time()
    image, info = preprocess(volume_hu, spacing_xyz_mm, return_info=True)
    t1 = time.time()
    lg = model.logits(image, official_forward=official_forward)            # [18, 2]
    if model.device.type == "cuda":
        torch.cuda.synchronize(model.device)
    t2 = time.time()
    # official: apply_softmax(output) = Softmax(dim=0) over the two logits, keep element 0
    probs = torch.softmax(lg, dim=1)[:, 0]
    return {
        "probabilities": {p: float(probs[i]) for i, p in enumerate(PATHOLOGIES)},
        "logits": {p: [float(lg[i, 0]), float(lg[i, 1])] for i, p in enumerate(PATHOLOGIES)},
        "preprocessed_shape": list(image.shape),
        "resampled_shape": info["resampled_shape"],
        "timing_s": {"preprocess": t1 - t0, "model": t2 - t1},
    }


def predict_nifti(path, model: CTClipZeroShot | None = None, official_forward: bool = False) -> dict:
    """`predict` on a .nii/.nii.gz holding HU; spacing from the header; no CSV slope/intercept."""
    t0 = time.time()
    data, spacing = load_nifti_hu(path)
    t1 = time.time()
    out = predict(data, spacing, model=model, official_forward=official_forward)
    out["path"] = str(path)
    out["input_shape"] = list(data.shape)
    out["spacing_xyz_mm"] = list(spacing)
    out["timing_s"]["load"] = t1 - t0
    return out
