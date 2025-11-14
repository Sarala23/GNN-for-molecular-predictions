import torch, numpy as np
from torch_geometric.loader import DataLoader
from sklearn.calibration import calibration_curve

@torch.no_grad()
def mc_dropout(model, loader, device, passes=20):
    model.train()  # keep dropout ON
    probs_all, ys = [], []
    for _ in range(passes):
        ps = []
        for batch in loader:
            batch = batch.to(device)
            logits = model(batch.x, batch.edge_index, batch.batch).view(-1)
            ps.append(torch.sigmoid(logits).cpu())
            if _ == 0: ys.append(batch.y.view(-1).float().cpu())
        probs_all.append(torch.cat(ps))
    probs = torch.stack(probs_all)                        # [T, N]
    mean = probs.mean(0).numpy()
    var  = probs.var(0).numpy()
    y    = torch.cat(ys).numpy()
    return mean, var, y

def ece_score(y_true, y_prob, n_bins=10):
    y_true = np.array(y_true).astype(int)
    y_prob = np.array(y_prob)
    frac_pos, mean_pred = calibration_curve(y_true, y_prob, n_bins=n_bins, strategy='uniform')
    # Expected Calibration Error
    bins = np.linspace(0,1,n_bins+1)
    idxs = np.digitize(y_prob, bins) - 1
    ece = 0.0
    for b in range(n_bins):
        mask = (idxs==b)
        if mask.sum()==0: continue
        conf = y_prob[mask].mean()
        acc  = y_true[mask].mean()
        ece += (mask.sum()/len(y_prob)) * abs(acc-conf)
    return float(ece), (frac_pos, mean_pred)
