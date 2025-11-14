import torch
from ogb.graphproppred import PygGraphPropPredDataset
from torch_geometric.loader import DataLoader

def get_molhiv():
    ds = PygGraphPropPredDataset(name="ogbg-molhiv")
    split = ds.get_idx_split()
    return ds, split

def loaders(batch_size=64, num_workers=0):
    ds, split = get_molhiv()
    tr = ds[split["train"]]
    va = ds[split["valid"]]
    te = ds[split["test"]]
    return (
        ds,
        DataLoader(tr, batch_size=batch_size, shuffle=True,  num_workers=num_workers),
        DataLoader(va, batch_size=batch_size, shuffle=False, num_workers=num_workers),
        DataLoader(te, batch_size=batch_size, shuffle=False, num_workers=num_workers),
    )
