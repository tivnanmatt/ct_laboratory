"""NV-Reason-CT (nvidia/NV-Reason-CT, OpenMDW-1.1) observer for the 18 CT-RATE findings.

Paper: Myronenko et al., "NV-Reason-CT: 3D Visual Language Model for CT Analysis", arXiv 2609.27511.
Reported CT-RATE validation (corrected v2 cohort, 3,002 reconstructions) macro AUROC 0.871 (Table 3),
fine-tuned VLM (SFT + GRPO on CT-RATE train + others), no classification head.

Scoring protocol of the paper (Sec. 5.1.1): thinking disabled, uniform prompt
    "{finding}: present or absent in this CT? Answer Yes (for present) or No (for absent)."
take the logits of "Yes" and "No" at the first generated position, 2-way softmax, P(Yes) = score.

Preprocessing = the model's own ImageLoader3D pipeline (MONAI): orient LPS, resample 2 mm iso
(bilinear), pad to 192^3 with -1000, anatomy-aware chest crop 192^3 (lung-HU heuristic), clip
[-1000, 1000] -> /1000. Here the LoadImaged step is replaced by an in-memory MetaTensor.

Input convention: hu[x, y, z] in CT-RATE valid_fixed NIfTI array order (LPS: +x -> patient left,
+y -> posterior, +z -> superior), spacing (sx, sy, sz) mm (= CTRate.get(...)["image"]).

Cost: 18 prefills of ~13.9k tokens (13,824 visual tokens) through a 4.7B bf16 model per volume.
Used by projects/lidc_static_ct_exposure_sweep/5_nvreason.py.  Import this module before anything else imports transformers.
"""
from __future__ import annotations

import os
import time

import numpy as np
import torch

import sys
sys.path.insert(0, os.path.join(os.environ.get("CTLAB_OBSERVER_DEPS", "/cache/deps"), "nvreason"))          # transformers 5.6 and friends: newer than the image, only for this model
MODEL_DIR = os.environ.get("NVREASON_DIR", "/models/nvreason")

PATHOLOGIES = ['Medical material', 'Arterial wall calcification', 'Cardiomegaly', 'Pericardial effusion',
               'Coronary artery wall calcification', 'Hiatal hernia', 'Lymphadenopathy', 'Emphysema',
               'Atelectasis', 'Lung nodule', 'Lung opacity', 'Pulmonary fibrotic sequela', 'Pleural effusion',
               'Mosaic attenuation pattern', 'Peribronchial thickening', 'Consolidation', 'Bronchiectasis',
               'Interlobular septal thickening']

PROMPT = "{finding}: present or absent in this CT? Answer Yes (for present) or No (for absent)."


def lps_affine(spacing_xyz_mm):
    sx, sy, sz = (float(s) for s in spacing_xyz_mm)
    return torch.diag(torch.tensor([-sx, -sy, sz, 1.0], dtype=torch.float64))


class NVReasonObserver:
    def __init__(self, device="cuda:0", model_dir=MODEL_DIR, findings=PATHOLOGIES):
        from monai.transforms import Compose
        from transformers import AutoModelForImageTextToText, AutoProcessor
        self.device = torch.device(device)
        self.findings = list(findings)
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_dir, trust_remote_code=True, dtype=torch.bfloat16, attn_implementation="sdpa",
            device_map={"": self.device}).eval()
        self.processor = AutoProcessor.from_pretrained(model_dir, trust_remote_code=True)
        ip3 = self.processor.image_processor_3d
        full = ip3.get_transforms()
        self._ip3 = ip3
        self._tf = Compose(full.transforms[1:])          # drop LoadImaged: input is an in-memory MetaTensor
        tok = self.processor.tokenizer
        self.yes_id = tok.encode("Yes", add_special_tokens=False)
        self.no_id = tok.encode("No", add_special_tokens=False)
        assert len(self.yes_id) == 1 and len(self.no_id) == 1, (self.yes_id, self.no_id)
        self.yes_id, self.no_id = self.yes_id[0], self.no_id[0]
        # one chat-formatted prompt per finding; image placeholder expanded by the processor
        self.texts = []
        for f in self.findings:
            msg = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT.format(finding=f)}]}]
            self.texts.append(self.processor.apply_chat_template(msg, tokenize=False, add_generation_prompt=True,
                                                                 enable_thinking=False))

    def preprocess(self, hu, spacing_xyz_mm, anatomy_region="chest"):
        from monai.data import MetaTensor
        if isinstance(hu, torch.Tensor):
            x = hu.detach().float().cpu()
        else:
            x = torch.as_tensor(np.asarray(hu, dtype=np.float32))
        img = MetaTensor(x[None], affine=lps_affine(spacing_xyz_mm))
        out = self._tf({"image": img, "anatomy_region": anatomy_region})["image"]
        out = out.as_subclass(torch.Tensor).contiguous()
        return self._ip3._apply_normalization(out, self._ip3.normalize_mode)   # [1, Z, Y, X] in [-1, 1]

    @torch.no_grad()
    def predict(self, hu, spacing_xyz_mm, anatomy_region="chest", prefix_cache=True) -> dict:
        vol = self.preprocess(hu, spacing_xyz_mm, anatomy_region)
        if prefix_cache:
            return self._predict_cached(vol)
        return self._predict_full(vol)

    @torch.no_grad()
    def _predict_cached(self, vol) -> dict:
        """Same logits as _predict_full, but the shared prefix (chat header + 13,824 image tokens + the common
        start of the user text) is encoded once; each finding then only runs its own suffix tokens on a copy
        of the prefix cache (KV for full-attention layers, recurrent state for linear-attention layers)."""
        import copy
        grid = torch.tensor([self._ip3.final_grid_size])
        encs = [self.processor.tokenizer([self._expand(t, grid)], return_tensors="pt")["input_ids"][0]
                for t in self.texts]
        # common prefix length over all prompts
        P = min(len(e) for e in encs)
        for i in range(P):
            if len({int(e[i]) for e in encs}) > 1:
                P = i
                break
        P -= 1                       # keep >= 1 token of suffix even if a prompt equals the prefix
        lm = self.model.model
        probs = {}
        cache = None
        for f, ids in zip(self.findings, encs):
            mm = torch.as_tensor(self.processor.create_mm_token_type_ids([ids.tolist()]))
            pos, _ = lm.get_rope_index(ids[None].to(self.device), image_grid_thw=grid.to(self.device),
                                       attention_mask=None, mm_token_type_ids=mm.to(self.device))
            if cache is None:
                pre = self.model(input_ids=ids[None, :P].to(self.device), mm_token_type_ids=mm[:, :P].to(self.device),
                                 pixel_values=vol[None].to(self.device, torch.bfloat16),
                                 image_grid_thw=grid.to(self.device), position_ids=pos[..., :P],
                                 use_cache=True, logits_to_keep=1)
                cache = pre.past_key_values
            c = copy.deepcopy(cache)
            # one token at a time: HF Qwen3.5 linear-attention layers only continue from the cached
            # recurrent state when seq_len == 1 (a multi-token chunk with a cache restarts from zero state)
            for j in range(P, len(ids)):
                out = self.model(input_ids=ids[None, j:j + 1].to(self.device), position_ids=pos[..., j:j + 1],
                                 past_key_values=c, use_cache=True, logits_to_keep=1)
            lg = out.logits[0, -1, [self.yes_id, self.no_id]].float()
            probs[f] = float(lg.softmax(-1)[0])
            del c, out
        return probs

    @torch.no_grad()
    def _predict_full(self, vol) -> dict:
        grid = torch.tensor([self._ip3.final_grid_size])
        probs = {}
        for f, text in zip(self.findings, self.texts):
            # tokenise with the processor (expands the image token), but feed our preprocessed volume
            enc = self.processor.tokenizer([self._expand(text, grid)], return_tensors="pt")
            mm = torch.as_tensor(self.processor.create_mm_token_type_ids(enc["input_ids"].tolist()))
            out = self.model(input_ids=enc["input_ids"].to(self.device), mm_token_type_ids=mm.to(self.device),
                             attention_mask=enc["attention_mask"].to(self.device),
                             pixel_values=vol[None].to(self.device, torch.bfloat16),
                             image_grid_thw=grid.to(self.device), use_cache=False, logits_to_keep=1)
            lg = out.logits[0, -1, [self.yes_id, self.no_id]].float()
            probs[f] = float(lg.softmax(-1)[0])
        return probs

    def _expand(self, text, grid):
        n = int(grid[0].prod()) // (self._ip3.merge_size ** 2)
        tok = self.processor.image_token
        return text.replace(tok, tok * n, 1)


_MODEL = None


def predict(hu, spacing, model: NVReasonObserver | None = None) -> dict:
    """hu[x, y, z] (LPS array order), spacing (sx, sy, sz) mm -> {finding: P(Yes)}."""
    global _MODEL
    if model is None:
        if _MODEL is None:
            _MODEL = NVReasonObserver("cuda:0")
        model = _MODEL
    return model.predict(hu, spacing)




REPORT_PROMPT = "Write a structured chest CT report."


@torch.no_grad()
def write_report(o: NVReasonObserver, hu, spacing_xyz_mm, max_new_tokens=768) -> str:
    """Free-text report for one volume (greedy decoding, thinking disabled): the model's other mode of use."""
    msg = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": REPORT_PROMPT}]}]
    text = o.processor.apply_chat_template(msg, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    vol = o.preprocess(hu, spacing_xyz_mm); grid = torch.tensor([o._ip3.final_grid_size]); dev = o.device
    enc = o.processor.tokenizer([o._expand(text, grid)], return_tensors="pt"); ids = enc["input_ids"]
    mm = torch.as_tensor(o.processor.create_mm_token_type_ids(ids.tolist()))
    g = o.model.generate(input_ids=ids.to(dev), attention_mask=enc["attention_mask"].to(dev), mm_token_type_ids=mm.to(dev),
                         pixel_values=vol[None].to(dev, torch.bfloat16), image_grid_thw=grid.to(dev),
                         max_new_tokens=max_new_tokens, do_sample=False, use_cache=True)
    return o.processor.batch_decode(g[:, ids.shape[1]:], skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
