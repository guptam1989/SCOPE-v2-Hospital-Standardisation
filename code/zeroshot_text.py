"""Text embeddings for zero-shot baselines (MedSigLIP and BiomedCLIP), averaged over a few fixed prompts per class.
Prompts were written once, before scoring, and are not tuned. writes features/text_<kind>_<enc>.npz (classes, T)
usage (from ~/fragmm, GPU): zeroshot_text.py"""
import os, subprocess, sys
import numpy as np, torch

dev = "cuda" if torch.cuda.is_available() else "cpu"
PROMPTS = {
    "ct": {"COVID": ["a chest CT scan showing COVID-19 pneumonia", "chest CT with bilateral ground-glass opacities of COVID-19"],
           "Normal": ["a normal chest CT scan", "chest CT with clear lungs and no abnormality"],
           "CAP": ["a chest CT scan showing community-acquired bacterial pneumonia", "chest CT with lobar consolidation of bacterial pneumonia"]},
    "camelyon": {"tumor": ["an H&E stained lymph node patch with metastatic breast carcinoma", "histopathology of lymph node containing tumor cells"],
                 "normal": ["an H&E stained patch of normal lymph node tissue", "histopathology of benign lymphoid tissue without tumor"]},
    "isic": {"malignant": ["a dermoscopy image of a malignant skin lesion", "dermoscopy of melanoma or basal cell carcinoma"],
             "benign": ["a dermoscopy image of a benign skin lesion", "dermoscopy of a benign melanocytic nevus"]},
    "fundus": {"referable": ["a fundus photograph showing moderate or severe diabetic retinopathy", "retinal image with haemorrhages and exudates of diabetic retinopathy"],
               "nonreferable": ["a fundus photograph with no or mild diabetic retinopathy", "a normal retinal fundus photograph"]},
    "cxr": {"abnormal": ["an abnormal chest X-ray", "a chest radiograph showing a lung or heart abnormality"],
            "normal": ["a normal chest X-ray", "a chest radiograph with no abnormal findings"]},
}
ONLY = sys.argv[1:]
if ONLY:
    PROMPTS = {k: v for k, v in PROMPTS.items() if k in ONLY}

from transformers import AutoModel, AutoTokenizer
try:
    tok = AutoTokenizer.from_pretrained("google/medsiglip-448")
except Exception:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "sentencepiece"], check=False)
    tok = AutoTokenizer.from_pretrained("google/medsiglip-448")
sm = AutoModel.from_pretrained("google/medsiglip-448").to(dev).eval()
import open_clip
bc, _, _ = open_clip.create_model_and_transforms("hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224")
bc = bc.to(dev).eval()
btok = open_clip.get_tokenizer("hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224")


@torch.no_grad()
def enc_text(texts):
    t = tok(texts, padding="max_length", max_length=64, truncation=True, return_tensors="pt").to(dev)
    a = sm.get_text_features(**t).float()
    b = bc.encode_text(btok(texts, context_length=256).to(dev)).float()
    n = lambda z: (z / z.norm(dim=1, keepdim=True)).mean(0).cpu().numpy()
    return n(a), n(b)


for kind, P in PROMPTS.items():
    cl = sorted(P)
    E = [enc_text(P[c]) for c in cl]
    for j, enc in enumerate(("medsiglip", "bclip")):
        np.savez(f"features/text_{kind}_{enc}.npz", classes=np.array(cl), T=np.stack([e[j] for e in E]))
    print("text", kind, cl, flush=True)
