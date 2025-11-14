# scripts/eval_ogb_hiv.py
import torch, os
from edgewise.models import build_model
from edgewise.data import get_molhiv, loaders
from edgewise.metrics import evaluate_auc
from edgewise.trainer import DEVICE

ckpt = os.path.join("output", "sage.pt")
if __name__ == "__main__":
    ds, tr, va, te = loaders(batch_size=64)
    sd = torch.load(ckpt, map_location=DEVICE)
    cfg = sd["cfg"]; state = sd["state_dict"]
    model = build_model(cfg["backbone"], cfg["in_ch"], cfg["hidden"], cfg["layers"], cfg["dropout"], cfg.get("edge_ch",0)).to(DEVICE)
    model.load_state_dict({k: v.to(DEVICE) for k, v in state.items()})
    print("val_auc:", evaluate_auc(model, va, DEVICE), "test_auc:", evaluate_auc(model, te, DEVICE))
