from .utils_rdkit import simple_edits, qed_sa, passes_lipinski, has_pains
import torch
from torch_geometric.data import Data
from torch_geometric.utils import from_networkx
import networkx as nx

def smiles_to_tg(smiles, featurizer):
    # Reuse your existing featurizer from dataset (atoms/bonds → Data)
    return featurizer(smiles)

def score_smiles(smiles, model, device, featurizer):
    g = smiles_to_tg(smiles, featurizer)
    if g is None: return None
    g = g.to(device)
    with torch.no_grad():
        p = torch.sigmoid(model(g.x, g.edge_index, g.batch).view(-1)).item()
    q, sa = qed_sa(smiles)
    filt = dict(lipinski=passes_lipinski(smiles), pains=has_pains(smiles))
    return dict(prob=p, qed=q, sa=sa, passes=filt)

def local_search(smiles, model, device, featurizer, k=16):
    cands = simple_edits(smiles)[:k]
    scored = []
    for s in cands:
        sc = score_smiles(s, model, device, featurizer)
        if sc is None: continue
        sc["smiles"]=s
        scored.append(sc)
    scored.sort(key=lambda d: (d["passes"]["lipinski"] and not d["passes"]["pains"], d["qed"] or 0, -(d["sa"] or 10), d["prob"]), reverse=True)
    return scored[:10]
