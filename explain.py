# edgewise/explain.py
import torch

@torch.no_grad()
def _ensure_float_x(data):
    # Return a clone where x is float (don’t mutate original dataloader copy)
    d = data.clone()
    if hasattr(d, "x"):
        d.x = d.x.float()
    return d

def gradient_saliency(model, data, device, call_model=None):
    """
    Simple & robust gradient saliency on node features.
    Returns:
      node_scores: [num_nodes] (L2 norm of d logit / d x_i)
      edge_scores: [num_edges] (zeros placeholder)
    """
    if call_model is None:
        def call_model(m, d):  # fallback
            return m(d)

    model.eval()
    d = _ensure_float_x(data).to(device)

    # Only node features receive gradients
    for p in model.parameters():
        p.requires_grad_(False)

    d.x.requires_grad_(True)

    logits = call_model(model, d).view(-1)
    # If a single-graph batch, logits has size [1]; for multi-graph, take sum
    prob = torch.sigmoid(logits).sum()
    model.zero_grad(set_to_none=True)
    prob.backward()

    # Node importance: ||grad_x_i||_2
    node_scores = d.x.grad.detach().norm(p=2, dim=-1).cpu()
    # Edge importance placeholder (you can replace with edge_mask from other explainers)
    num_edges = d.edge_index.size(1) if hasattr(d, "edge_index") else 0
    edge_scores = torch.zeros(num_edges, dtype=torch.float32)

    return node_scores, edge_scores
