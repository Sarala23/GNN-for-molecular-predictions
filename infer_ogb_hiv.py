# scripts/infer_ogb_hiv.py
# simple “smoke test” inference on a few graphs
from edgewise.trainer import DEVICE
from edgewise.data import loaders
from edgewise.models import build_model
import torch, os
if __name__ == "__main__":
    ds, tr, va, te = loaders(batch_size=16)
    ckpt = torch.load(os.path.join("output", "sage.pt"), map_location=DEVICE)
    cfg, state = ckpt["cfg"], ckpt["state_dict"]
    model = build_model(cfg["backbone"], cfg["in_ch"], cfg["hidden"], cfg["layers"], cfg["dropout"], cfg.get("edge_ch",0)).to(DEVICE)
    model.load_state_dict({k: v.to(DEVICE) for k, v in state.items()}); model.eval()
    batch = next(iter(te)).to(DEVICE)
    logits = model(batch)
    print("logits shape:", logits.shape)
