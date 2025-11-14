import torch
from torch import nn
import torch.nn.functional as F
from torch_geometric.nn import GINConv, GCNConv, SAGEConv, GATConv, NNConv, global_mean_pool

class GIN(nn.Module):
    def __init__(self, in_ch, hidden=128, out_ch=1, layers=5, dropout=0.3):
        super().__init__()
        self.convs = nn.ModuleList()
        last = in_ch
        for _ in range(layers):
            mlp = nn.Sequential(nn.Linear(last, hidden), nn.ReLU(), nn.Linear(hidden, hidden))
            self.convs.append(GINConv(mlp)); last = hidden
        self.dropout = nn.Dropout(dropout); self.head = nn.Linear(hidden, out_ch)
    def forward(self, x, edge_index, batch, edge_attr=None):
        x = x.float()
        for conv in self.convs: x = self.dropout(F.relu(conv(x, edge_index)))
        x = global_mean_pool(x, batch); return self.head(x)

class GCN(nn.Module):
    def __init__(self, in_ch, hidden=128, out_ch=1, layers=3, dropout=0.3):
        super().__init__()
        self.layers = nn.ModuleList([GCNConv(in_ch if i==0 else hidden, hidden) for i in range(layers)])
        self.dropout = nn.Dropout(dropout); self.head = nn.Linear(hidden, out_ch)
    def forward(self, x, edge_index, batch, edge_attr=None):
        x = x.float()
        for conv in self.layers: x = self.dropout(F.relu(conv(x, edge_index)))
        x = global_mean_pool(x, batch); return self.head(x)

class SAGE(nn.Module):
    def __init__(self, in_ch, hidden=128, out_ch=1, layers=3, dropout=0.3):
        super().__init__()
        self.layers = nn.ModuleList([SAGEConv(in_ch if i==0 else hidden, hidden) for i in range(layers)])
        self.dropout = nn.Dropout(dropout); self.head = nn.Linear(hidden, out_ch)
    def forward(self, x, edge_index, batch, edge_attr=None):
        x = x.float()
        for conv in self.layers: x = self.dropout(F.relu(conv(x, edge_index)))
        x = global_mean_pool(x, batch); return self.head(x)

class GAT(nn.Module):
    def __init__(self, in_ch, hidden=128, out_ch=1, layers=3, heads=4, dropout=0.3):
        super().__init__()
        assert hidden % heads == 0
        self.layers = nn.ModuleList(); last = in_ch
        for _ in range(layers):
            self.layers.append(GATConv(last, hidden//heads, heads=heads, dropout=dropout, concat=True))
            last = hidden
        self.dropout = nn.Dropout(dropout); self.head = nn.Linear(hidden, out_ch)
    def forward(self, x, edge_index, batch, edge_attr=None):
        x = x.float()
        for conv in self.layers: x = self.dropout(F.elu(conv(x, edge_index)))
        x = global_mean_pool(x, batch); return self.head(x)

class NNCONV(nn.Module):
    def __init__(self, in_ch, edge_ch, hidden=128, out_ch=1, layers=3, dropout=0.3):
        super().__init__()
        self.layers = nn.ModuleList(); last = in_ch
        for _ in range(layers):
            net = nn.Sequential(nn.Linear(edge_ch, hidden), nn.ReLU(), nn.Linear(hidden, hidden*last))
            self.layers.append(NNConv(last, hidden, net)); last = hidden
        self.dropout = nn.Dropout(dropout); self.head = nn.Linear(hidden, out_ch)
    def forward(self, x, edge_index, batch, edge_attr=None):
        x = x.float()
        if edge_attr is None: edge_attr = x.new_zeros((edge_index.size(1), 1))
        for conv in self.layers: x = self.dropout(F.relu(conv(x, edge_index, edge_attr.float())))
        x = global_mean_pool(x, batch); return self.head(x)

def build_model(backbone, in_ch, out_ch=1, hidden=256, layers=5, dropout=0.3, heads=4, edge_ch=3):
    if backbone == "gin":   return GIN(in_ch, hidden, out_ch, layers, dropout)
    if backbone == "gcn":   return GCN(in_ch, hidden, out_ch, layers, dropout)
    if backbone == "sage":  return SAGE(in_ch, hidden, out_ch, layers, dropout)
    if backbone == "gat":   return GAT(in_ch, hidden, out_ch, layers, heads, dropout)
    if backbone == "nnconv":return NNCONV(in_ch, edge_ch, hidden, out_ch, layers, dropout)
    raise ValueError(backbone)
