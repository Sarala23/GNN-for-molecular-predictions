import os, json, torch, numpy as np
from torch import optim
from ogb.graphproppred import Evaluator
from .data import loaders
from .models import build_model

def _eval(model, loader, device):
    model.eval(); y_true=[]; y_prob=[]; losses=[]
    crit = torch.nn.BCEWithLogitsLoss()
    with torch.no_grad():
        for b in loader:
            b = b.to(device)
            logit = model(b.x.float(), b.edge_index, b.batch, getattr(b,"edge_attr",None)).view(-1)
            y = b.y.view(-1).float()
            losses.append(crit(logit, y).item())
            y_true.append(y.cpu().numpy())
            y_prob.append(torch.sigmoid(logit).cpu().numpy())
    y_true = np.concatenate(y_true); y_prob = np.concatenate(y_prob)
    rocauc = Evaluator("ogbg-molhiv").eval({"y_true": y_true.reshape(-1,1), "y_pred": y_prob.reshape(-1,1)})["rocauc"]
    return float(np.mean(losses)), float(rocauc)

def train_once(outdir="outputs/ogb_hiv", backbone="gin", hidden=256, layers=5, dropout=0.3,
               heads=4, batch_size=64, epochs=5, lr=5e-4, seed=42, amp=True):
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    device = torch.device("cpu")
    os.makedirs(outdir, exist_ok=True)

    ds, tr, va, te = loaders(batch_size=batch_size)
    in_ch  = ds.num_node_features
    edge_ch = ds[0].edge_attr.size(-1) if hasattr(ds[0],"edge_attr") and ds[0].edge_attr is not None else 1
    model = build_model(backbone, in_ch, 1, hidden, layers, dropout, heads, edge_ch).to(device)

    opt = optim.AdamW(model.parameters(), lr=lr)
    scaler = torch.cuda.amp.GradScaler(enabled=(amp and device.type=="cuda"))
    crit = torch.nn.BCEWithLogitsLoss()

    cfg = dict(backbone=backbone, hidden=hidden, layers=layers, dropout=dropout, heads=heads,
               batch_size=batch_size, epochs=epochs, lr=lr, seed=seed, in_ch=in_ch, edge_ch=edge_ch)
    json.dump(cfg, open(os.path.join(outdir,"config.json"), "w"), indent=2)

    best = -1.0
    for ep in range(1, epochs+1):
        model.train()
        for b in tr:
            b = b.to(device)
            with torch.cuda.amp.autocast(enabled=(amp and device.type=="cuda")):
                logit = model(b.x.float(), b.edge_index, b.batch, getattr(b,"edge_attr",None)).view(-1)
                y = b.y.view(-1).float()
                loss = crit(logit, y)
            opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
        vl, va_auc = _eval(model, va, device)
        if va_auc > best:
            best = va_auc
            torch.save({"state_dict": model.state_dict()}, os.path.join(outdir, "best.pt"))
        torch.save({"state_dict": model.state_dict()}, os.path.join(outdir, "last.pt"))
        print(f"Epoch {ep:03d} | val_loss {vl:.4f} | val_auc {va_auc:.4f} | best {best:.4f}")

    tl, te_auc = _eval(model, te, device)
    json.dump(dict(best_val_auc=best, test_auc=te_auc, test_loss=tl),
              open(os.path.join(outdir,"report.json"), "w"), indent=2)
    return cfg, dict(best_val_auc=best, test_auc=te_auc, test_loss=tl)
