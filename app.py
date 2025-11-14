
import os, sys, json, glob, inspect, io, time, re
from types import SimpleNamespace
from typing import Optional, Tuple, List

import numpy as np
import numpy as _np
import torch as _torch
import torch
import streamlit as st
import requests
from urllib.parse import quote as _urlquote


ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
if ROOT not in sys.path:
    sys.path.append(ROOT)


from edgewise.models import build_model
from edgewise.trainer import train_once
import edgewise.data as _edata


try:
    from edgewise.chemviz import rdkit_available as _rdkit_available_flag
    from edgewise.chemviz import compute_props as _compute_props_external
    from edgewise.chemviz import draw_mol as _draw_mol_external
except Exception:
    _rdkit_available_flag = None
    _compute_props_external = None
    _draw_mol_external = None


st.set_page_config(
    page_title="GraphMolNet: Intelligent Molecular Graph Learning for Drug Discovery",
    layout="wide",
)
st.title("GraphMolNet: Intelligent Molecular Graph Learning for Drug Discovery")

DATA_ROOT = "data"
RUNS_ROOT = os.path.join("outputs", "ogb_hiv")
os.makedirs(RUNS_ROOT, exist_ok=True)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")



@st.cache_data(show_spinner=False, ttl=24 * 3600)
def _http_get_json(url: str, headers=None, timeout=15, retries=3, backoff=0.8):
    """
    Simple GET JSON with retries & exponential backoff.
    Returns (ok, json_or_None, status, err_message).
    """
    headers = headers or {"User-Agent": "GraphMolNet/1.0 (Streamlit RDKit tab)"}
    err = None
    status = None
    for i in range(max(1, retries)):
        try:
            r = requests.get(url, headers=headers, timeout=timeout)
            status = r.status_code
            if r.status_code == 200:
                try:
                    return True, r.json(), r.status_code, ""
                except Exception as je:
                    err = f"JSON parse error: {je}"
            elif r.status_code in (429, 502, 503, 504):
                err = f"HTTP {r.status_code}"
            else:
                err = f"HTTP {r.status_code}: {r.text[:160]}"
        except Exception as e:
            err = str(e)

        if i < retries - 1:
            time.sleep((i + 1) * backoff)

    return False, None, status, err


def _normalize_common_names(name: str) -> str:
    """Map common/brand names to a more canonical search term."""
    n = name.strip().lower()
    fixes = {
        "tylenol": "acetaminophen",
        "paracetamol": "acetaminophen",
        "panadol": "acetaminophen",
        "dettol": "chloroxylenol",
        "isopropyl alcohol": "isopropanol",
        "rubbing alcohol": "isopropanol",
        "vitamin c": "ascorbic acid",
        "vitamin b3": "niacin",
        "ibuprofin": "ibuprofen",
        "aspirin": "aspirin",
        "menthol": "menthol",
    }
    return fixes.get(n, name)


def _fetch_smiles_pubchem(name: str, limit: int = 10):
    """
    PubChem 2-step (name -> CIDs -> CanonicalSMILES).
    Returns ([smiles], debug_msg).
    """
    q = _urlquote(_normalize_common_names(name))
   
    url_cids = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/{q}/cids/JSON"
    ok, js, _, err = _http_get_json(url_cids)
    if not ok or not js or "IdentifierList" not in js:
        return [], f"PubChem CID lookup failed: {err or 'no cids'}"

    cids = js.get("IdentifierList", {}).get("CID", [])[:limit]
    if not cids:
        return [], "PubChem returned no CIDs"

  
    cid_str = ",".join(map(str, cids))
    url_smiles = (
        f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/cid/{cid_str}/"
        "property/CanonicalSMILES/JSON"
    )
    ok2, js2, _, err2 = _http_get_json(url_smiles)
    if not ok2 or "PropertyTable" not in js2:
        return [], f"PubChem SMILES fetch failed: {err2 or 'no PropertyTable'}"

    props = js2.get("PropertyTable", {}).get("Properties", [])
    smiles = [p.get("CanonicalSMILES") for p in props if p.get("CanonicalSMILES")]
    uniq = []
    for s in smiles:
        if s and s not in uniq:
            uniq.append(s)
    return uniq[:limit], ""


def _fetch_smiles_chembl(name: str, limit: int = 10):
    """
    ChEMBL /search endpoint (covers pref_name + synonyms).
    Returns ([smiles], debug_msg).
    """
    q = _urlquote(_normalize_common_names(name))
    url = f"https://www.ebi.ac.uk/chembl/api/data/molecule/search.json?q={q}&limit=50"
    ok, js, _, err = _http_get_json(url, headers={"Accept": "application/json"})
    if not ok or not js:
        return [], f"ChEMBL search failed: {err or 'no json'}"

    out = []
    for hit in js.get("molecules", []) or []:
        mstruct = hit.get("molecule_structures") or {}
        smi = mstruct.get("canonical_smiles")
        if smi and smi not in out:
            out.append(smi)
        if len(out) >= limit:
            break
    return out, ""



_LOCAL_FALLBACK = {
    "aspirin": "CC(=O)Oc1ccccc1C(=O)O",
    "ibuprofen": "CC(C)CC1=CC=C(C(C)C(=O)O)C=C1",
    "caffeine": "Cn1cnc2n(C)c(=O)n(C)c(=O)c12",
    "acetaminophen": "CC(=O)NC1=CC=C(O)C=C1O",
    "paracetamol": "CC(=O)NC1=CC=C(O)C=C1O",
    "menthol": "CC(C)C1CCC(C)CC1O",
    "chloroxylenol": "CC1=CC(Cl)=CC(C)=C1O",
    "benzene": "c1ccccc1",
    "ethanol": "CCO",
}


@st.cache_data(show_spinner=False, ttl=24 * 3600)
def fetch_smiles_by_name(name: str, limit: int = 10):
    """
    High-level lookup used by the UI.
    Returns (source, [smiles], debug_msg).
    """
   
    smiles1, msg1 = _fetch_smiles_pubchem(name, limit=limit)
    if smiles1:
        return "PubChem", smiles1, ""


    smiles2, msg2 = _fetch_smiles_chembl(name, limit=limit)
    if smiles2:
        return "ChEMBL", smiles2, ""

    
    key = _normalize_common_names(name).strip().lower()
    if key in _LOCAL_FALLBACK:
        return "Local fallback", [_LOCAL_FALLBACK[key]], ""

    return "None", [], f"{msg1 or ''} | {msg2 or ''}"



def _try_import_rdkit():
    try:
        from rdkit import Chem
        from rdkit.Chem import Descriptors, rdMolDescriptors, Crippen, QED, Draw
        from rdkit.Chem.FilterCatalog import FilterCatalog, FilterCatalogParams
        return {
            "Chem": Chem,
            "Descriptors": Descriptors,
            "rdMolDescriptors": rdMolDescriptors,
            "Crippen": Crippen,
            "QED": QED,
            "Draw": Draw,
            "FilterCatalog": FilterCatalog,
            "FilterCatalogParams": FilterCatalogParams,
        }
    except Exception:
        return None

_RD = _try_import_rdkit()

def rdkit_available() -> bool:
    if _rdkit_available_flag is not None:
        return bool(_rdkit_available_flag)
    return _RD is not None

def _mol_from_smiles(s: str):
    if not rdkit_available():
        return None
    Chem = _RD["Chem"]
    try:
        m = Chem.MolFromSmiles(s)
        if m is None:
            return None
        Chem.SanitizeMol(m)
        return m
    except Exception:
        return None

def _structural_alert_catalog():
    if not rdkit_available():
        return None
    FilterCatalog, FilterCatalogParams = _RD["FilterCatalog"], _RD["FilterCatalogParams"]
    params = FilterCatalogParams()
    params.AddCatalog(FilterCatalogParams.FilterCatalogs.PAINS_A)
    params.AddCatalog(FilterCatalogParams.FilterCatalogs.PAINS_B)
    params.AddCatalog(FilterCatalogParams.FilterCatalogs.PAINS_C)
    params.AddCatalog(FilterCatalogParams.FilterCatalogs.BRENK)
    return FilterCatalog(params)

_ALERT_CAT = _structural_alert_catalog() if rdkit_available() else None

def _structural_alerts(mol) -> Tuple[int, List[str]]:
    if not (_ALERT_CAT and mol):
        return 0, []
    hits = []
    try:
        for entry in _ALERT_CAT.GetMatches(mol):
            name = entry.GetDescription()
            if name:
                hits.append(name)
    except Exception:
        pass
    return len(hits), hits

def _predict_logS_heuristic(mol) -> float:
    # logS ≈ 0.54 - 1.5*logP - 0.01*(MW - 40)
    D, Crippen = _RD["Descriptors"], _RD["Crippen"]
    mw = D.MolWt(mol)
    logP = Crippen.MolLogP(mol)
    return float(0.54 - 1.5 * logP - 0.01 * (mw - 40.0))

def _solubility_class(logS: float) -> str:
    if logS > -2.0:
        return "High"
    if logS > -4.0:
        return "Moderate"
    return "Low"

def _lipinski_violations(mol) -> int:
    D, rdMD, Crippen = _RD["Descriptors"], _RD["rdMolDescriptors"], _RD["Crippen"]
    mw   = D.MolWt(mol)
    logP = Crippen.MolLogP(mol)
    hbd  = rdMD.CalcNumHBD(mol)
    hba  = rdMD.CalcNumHBA(mol)
    return int((mw > 500) + (logP > 5) + (hbd > 5) + (hba > 10))

def _veber_ok(mol) -> bool:
    rdMD = _RD["rdMolDescriptors"]
    tpsa = rdMD.CalcTPSA(mol)
    rot  = rdMD.CalcNumRotatableBonds(mol)
    return (tpsa <= 140) and (rot <= 10)

def _overall_risk(alerts: int, lip_v: int, logP: float) -> str:
    if alerts >= 2 or lip_v >= 2 or logP >= 6:
        return "High"
    if alerts == 1 or lip_v == 1 or logP >= 4.5:
        return "Medium"
    return "Low"

def _compute_props_local(smiles: str) -> dict:
    if not rdkit_available():
        return {"smiles": smiles, "valid": False, "error": "RDKit not installed"}
    Chem, D, rdMD, Crippen, QED = (
        _RD["Chem"],
        _RD["Descriptors"],
        _RD["rdMolDescriptors"],
        _RD["Crippen"],
        _RD["QED"],
    )
    mol = _mol_from_smiles(smiles)
    if mol is None:
        return {"smiles": smiles, "valid": False, "error": "Invalid SMILES"}
    try:
        mw   = D.MolWt(mol)
        logP = Crippen.MolLogP(mol)
        tpsa = rdMD.CalcTPSA(mol)
        hba  = rdMD.CalcNumHBA(mol)
        hbd  = rdMD.CalcNumHBD(mol)
        rot  = rdMD.CalcNumRotatableBonds(mol)
        ring = rdMD.CalcNumRings(mol)
        fsp3 = rdMD.CalcFractionCSP3(mol)
        try:
            qed = QED.qed(mol)
        except Exception:
            qed = float("nan")
        logS = _predict_logS_heuristic(mol)
        solC = _solubility_class(logS)
        lipv = _lipinski_violations(mol)
        vebr = _veber_ok(mol)
        n_alerts, alert_list = _structural_alerts(mol)
        risk = _overall_risk(n_alerts, lipv, logP)
        return {
            "smiles": smiles,
            "valid": True,
            "MolWt": round(mw, 2),
            "LogP": round(logP, 2),
            "TPSA": round(tpsa, 2),
            "HBA": int(hba),
            "HBD": int(hbd),
            "RotBonds": int(rot),
            "Rings": int(ring),
            "FracSP3": round(fsp3, 3),
            "QED": float(round(qed, 3)) if qed == qed else float("nan"),
            "logS_ESOL": round(logS, 2),
            "SolubilityClass": solC,
            "LipinskiViolations": int(lipv),
            "VeberPass": bool(vebr),
            "ToxAlerts": int(n_alerts),
            "AlertNames": "; ".join(alert_list[:10]),
            "OverallRisk": risk,
        }
    except Exception as e:
        return {"smiles": smiles, "valid": False, "error": repr(e)}

def _draw_mol_local(smiles: str):
    if not rdkit_available():
        return None
    Draw = _RD["Draw"]
    m = _mol_from_smiles(smiles)
    if m is None:
        return None
   
    return Draw.MolToImage(m, size=(360, 280))


def compute_props(smiles: str) -> dict:
    if _compute_props_external is not None:
        try:
            return _compute_props_external(smiles)
        except Exception:
            pass
    return _compute_props_local(smiles)

def draw_mol(smiles: str):
    if _draw_mol_external is not None:
        try:
            return _draw_mol_external(smiles)
        except Exception:
            pass
    return _draw_mol_local(smiles)



def outdir_for(backbone: str) -> str:
    d = os.path.join(RUNS_ROOT, backbone)
    os.makedirs(d, exist_ok=True)
    return d

def list_runs():
    runs = []
    for d in sorted(glob.glob(os.path.join(RUNS_ROOT, "*"))):
        cfg = os.path.join(d, "config.json")
        ck  = os.path.join(d, "best.pt")
        if os.path.exists(cfg) and os.path.exists(ck):
            runs.append(os.path.basename(d))
    return runs

def _safe_get_molhiv_meta(batch_size: int = 64, return_meta: bool = True,
                          device: Optional[str] = None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    try:
        return _edata.get_molhiv(root=DATA_ROOT, batch_size=batch_size,
                                 return_meta=return_meta, device=device)
    except TypeError:
        pass
    try:
        return _edata.get_molhiv(batch_size=batch_size,
                                 return_meta=return_meta, device=device)
    except TypeError:
        pass
    try:
        return _edata.get_molhiv(batch_size=batch_size)
    except TypeError:
        pass
    return _edata.get_molhiv()

def _call_model(model, data):
    sig = inspect.signature(model.forward)
    params = list(sig.parameters.keys())
   
    if len(params) == 1 or (len(params) >= 1 and params[0] == "data"):
        try:
            return model(data)
        except TypeError:
            pass
   
    kw = {}
    for name in params:
        if name == "self":
            continue
        if hasattr(data, name):
            kw[name] = getattr(data, name)
    if "x" in params and "x" not in kw and hasattr(data, "x"):
        kw["x"] = data.x
    if "edge_index" in params and "edge_index" not in kw and hasattr(data, "edge_index"):
        kw["edge_index"] = data.edge_index
    if "batch" in params and "batch" not in kw and hasattr(data, "batch"):
        kw["batch"] = data.batch
    if "edge_attr" in params and "edge_attr" not in kw and hasattr(data, "edge_attr"):
        kw["edge_attr"] = getattr(data, "edge_attr", None)
    return model(**kw)

def load_model_and_data(run_name: str, device_override: Optional[str] = None,
                        eval_batch: Optional[int] = None):
    run_dir   = os.path.join(RUNS_ROOT, run_name)
    cfg_path  = os.path.join(run_dir, "config.json")
    ckpt_path = os.path.join(run_dir, "best.pt")
    if not (os.path.exists(cfg_path) and os.path.exists(ckpt_path)):
        raise FileNotFoundError(f"Missing config/best.pt in {run_dir}")

    with open(cfg_path, "r") as f:
        cfg = json.load(f)

    device = torch.device(device_override or ("cuda" if torch.cuda.is_available() else "cpu"))

    model = build_model(
        backbone=cfg["backbone"],
        in_ch=cfg["in_ch"],
        out_ch=1,
        hidden=cfg["hidden"],
        layers=cfg["layers"],
        dropout=cfg.get("dropout", 0.3),
        heads=cfg.get("heads", 4),
        edge_ch=cfg.get("edge_ch", 3),
    ).to(device)

    sd = torch.load(ckpt_path, map_location=device)
    sd = sd.get("state_dict", sd)
    model.load_state_dict(sd, strict=False)
    model.eval()

    try:
        from edgewise.data import loaders
        ds, tr, va, te = loaders(batch_size=eval_batch or cfg.get("batch_size", 64))
        ldrs = SimpleNamespace(train=tr, valid=va, test=te)
    except Exception:
        ds, split = _edata.get_molhiv(batch_size=eval_batch or cfg.get("batch_size", 64))
        ldrs = SimpleNamespace(
            train=split.get("train_loader") or split.get("train"),
            valid=split.get("valid_loader") or split.get("valid"),
            test =split.get("test_loader")  or split.get("test"),
        )
    return model, ldrs, device, cfg, run_dir

def _ece_score(y_true: _np.ndarray, y_prob: _np.ndarray, n_bins: int = 15):
    y_true = y_true.astype(_np.float32).reshape(-1)
    y_prob = y_prob.astype(_np.float32).reshape(-1)
    bins = _np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    frac_pos, mean_pred = [], []
    N = max(len(y_true), 1)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        if i < n_bins - 1:
            m = (y_prob >= lo) & (y_prob < hi)
        else:
            m = (y_prob >= lo) & (y_prob <= hi)
        if not m.any():
            frac_pos.append(0.0)
            mean_pred.append(0.0)
            continue
        p_hat = y_prob[m].mean()
        acc = y_true[m].mean()
        ece += (m.sum() / N) * abs(acc - p_hat)
        frac_pos.append(float(acc))
        mean_pred.append(float(p_hat))
    return float(ece), (_np.array(frac_pos), _np.array(mean_pred))

def _call_model_on_batch(model, b):
    try:
        return model(b)
    except TypeError:
        pass
    x = getattr(b, "x", None)
    edge_index = getattr(b, "edge_index", None)
    batch = getattr(b, "batch", None)
    edge_attr = getattr(b, "edge_attr", None)
    kwargs = dict(x=x, edge_index=edge_index, batch=batch)
    if edge_attr is not None:
        try:
            return model(**{**kwargs, "edge_attr": edge_attr})
        except TypeError:
            pass
        return model(**{**kwargs, "edge_weight": edge_attr})
    try:
        return model(x, edge_index, batch)
    except TypeError:
        return model(**kwargs)

@_torch.no_grad()
def _mc_dropout_eval(model, loader, device, passes: int = 20):
    model.to(device)
    model.train()  
    runs = []
    y_true = None
    for t in range(int(passes)):
        run_probs = []
        for b in loader:
            b = b.to(device)
            out = _call_model_on_batch(model, b)
            prob = _torch.sigmoid(out.view(-1)).detach().cpu()
            run_probs.append(prob)
            if t == 0:
                yt = b.y.view(-1).detach().cpu()
                y_true = yt if y_true is None else _torch.cat([y_true, yt], dim=0)
        runs.append(_torch.cat(run_probs, dim=0))
    probs_TN = _torch.stack(runs, dim=0)
    mean_prob = probs_TN.mean(dim=0).numpy()
    var_prob  = probs_TN.var(dim=0, unbiased=False).numpy()
    return mean_prob, var_prob, y_true.numpy()



with st.sidebar:
    st.header("Run selector")
    available_runs = list_runs()
    selected_run = st.selectbox(
        "Pick a trained run (folder under outputs/ogb_hiv)",
        available_runs,
        index=0 if available_runs else None,
    )
    st.caption(f"Runs path: `{RUNS_ROOT}`")
    st.write("Detected device:", "CUDA" if torch.cuda.is_available() else "CPU")



tabs = st.tabs([
    "Dataset", "Train", "Evaluate", "Artifacts",
    "Uncertainty", "Explain", "Molecular Properties",
])


with tabs[0]:
    st.subheader("Dataset overview")
    from edgewise.data import get_molhiv
    ds, split = get_molhiv()
    st.json({
        "num_graphs": len(ds),
        "features": getattr(ds, "num_node_features", None),
        "edge_features": getattr(ds, "num_edge_features", 0) or 3,
        "train": len(split["train"]),
        "valid": len(split["valid"]),
        "test": len(split["test"]),
    })


with tabs[1]:
    st.subheader("Train a new model")

    col1, col2, col3 = st.columns(3)
    with col1:
        backbone = st.selectbox("Backbone", ["gin", "gcn", "sage", "gat", "nnconv"], index=0)
        layers   = st.number_input("Layers", 2, 8, 5, 1)
        hidden   = st.number_input("Hidden", 32, 1024, 256, 32)
    with col2:
        dropout  = st.slider("Dropout", 0.0, 0.8, 0.30, 0.05)
        batch    = st.number_input("Batch size", 8, 256, 64, 8)
        epochs   = st.number_input("Epochs", 1, 200, 5, 1)
    with col3:
        lr       = st.number_input("Learning rate", 1e-5, 5e-3, 5e-4, format="%.5f")
        force_cpu = st.checkbox("Force CPU", value=False)
        use_amp   = st.checkbox("AMP (CUDA only)", value=torch.cuda.is_available())

    if st.button("Start training"):
        device_str = "cpu" if force_cpu else ("cuda" if torch.cuda.is_available() else "cpu")
        amp = (device_str == "cuda") and bool(use_amp)
        run_dir = outdir_for(backbone)

        with st.spinner(f"Training on {device_str.upper()}… saving to {run_dir}"):
            cfg, rep = train_once(
                run_dir,
                backbone,
                int(hidden),
                int(layers),
                float(dropout),
                4,                         
                int(batch),
                int(epochs),
                float(lr),
                42,
                amp=amp,
            )

        st.success(rep)
        st.caption("Saved: best.pt, last.pt, config.json, report.json")


with tabs[2]:
    st.subheader("Evaluate a trained run")

    if not selected_run:
        st.warning("No trained runs found. Train a model first.")
    else:
        try:
            model, loaders, device, cfg, run_dir = load_model_and_data(selected_run)
            from ogb.graphproppred import Evaluator
            evaluator = Evaluator("ogbg-molhiv")

            y_true, y_pred = [], []
            model.eval()
            with torch.no_grad():
                test_iter = getattr(loaders, "test", None) or getattr(loaders, "te", None)
                for b in test_iter:
                    b = b.to(device)
                    logits = _call_model(model, b)
                    logits = logits.view(-1)
                    y_pred.append(torch.sigmoid(logits).detach().cpu().numpy())
                    y_true.append(b.y.view(-1).detach().cpu().numpy())

            y_true = np.concatenate(y_true)
            y_pred = np.concatenate(y_pred)
            out = evaluator.eval({
                "y_true": y_true.reshape(-1, 1),
                "y_pred": y_pred.reshape(-1, 1),
            })
            st.success({"run": selected_run, "test_auc": float(out["rocauc"])})
        except Exception as e:
            st.error(f"Evaluation error: {e}")


with tabs[3]:
    st.subheader("Artifacts")
    if not selected_run:
        st.warning("No trained runs found.")
    else:
        run_dir = os.path.join(RUNS_ROOT, selected_run)
        files = ["config.json", "best.pt", "last.pt", "report.json"]
        st.write({f: os.path.exists(os.path.join(run_dir, f)) for f in files})
        rep = os.path.join(run_dir, "report.json")
        if os.path.exists(rep):
            st.json(json.load(open(rep, "r")))


with tabs[4]:
    st.subheader("MC-Dropout Uncertainty")
    passes = st.slider("MC passes", 5, 50, 20, 5)
    eval_bs = st.slider("Batch size (eval)", 16, 256, 128, 16)

    if st.button("Run uncertainty on test split"):
        if not selected_run:
            st.warning("Train a model first.")
        else:
            try:
                model, loaders, device, cfg, _ = load_model_and_data(
                    selected_run, eval_batch=eval_bs
                )
                test_loader = getattr(loaders, "test", None) or getattr(loaders, "te", None)
                if test_loader is None:
                    raise RuntimeError("No test loader found.")

                mean, var, y = _mc_dropout_eval(model, test_loader, device, passes=int(passes))
                ece, (frac_pos, mean_pred) = _ece_score(y, mean)

                st.success(f"ECE (Expected Calibration Error) = {ece:.4f}")
                import matplotlib.pyplot as plt
                fig = plt.figure()
                plt.plot(mean_pred, frac_pos, marker="o")
                plt.plot([0, 1], [0, 1], "--")
                plt.xlabel("Mean predicted probability")
                plt.ylabel("Fraction positive")
                plt.title("Reliability curve (MC-Dropout)")
                st.pyplot(fig)

                st.caption(
                    f"Predictive uncertainty (mean variance across test set): {var.mean():.6f}"
                )
            except Exception as e:
                st.error(f"Uncertainty error: {e}")


with tabs[5]:
    st.subheader("Explain (gradient saliency on one test batch)")
    if st.button("Explain one"):
        if not selected_run:
            st.warning("Train a model first.")
        else:
            try:
                from edgewise.explain import gradient_saliency
                model, loaders, device, cfg, _ = load_model_and_data(selected_run)
                test_iter = getattr(loaders, "test", None) or getattr(loaders, "te", None)
                data = next(iter(test_iter))
                node_scores, edge_scores = gradient_saliency(
                    model, data, device, call_model=_call_model
                )
                st.write("Node saliency (first 25):", node_scores[:25].tolist())
                st.write("Edge saliency (first 25):", edge_scores[:25].tolist())
            except Exception as e:
                st.error(f"Explain error: {e}")


with tabs[6]:
    st.subheader("Molecular Properties (RDKit)")
    st.caption(
        "Compute physicochemical properties (LogP, TPSA, QED, HBA/HBD), ESOL logS class, "
        "and rule-based filters (Lipinski, Veber, PAINS/Brenk)."
    )

    if not rdkit_available():
        st.error(
            "RDKit is not installed. Install it to enable this tab.\n\n"
            "• Conda (recommended):  `conda install -c conda-forge rdkit -y`\n"
            "• Pip (mac/arm with prebuilt wheels): `pip install rdkit-pypi`\n"
        )
    else:
        subtab_batch, subtab_single = st.tabs(["Batch (CSV)", "Single SMILES"])

     
        with subtab_batch:
            st.caption(
                "Upload a CSV with a column named **smiles**. "
                "Click **Predict (Batch)** to compute properties for all rows."
            )
            up = st.file_uploader("CSV with 'smiles' column", type=["csv"])

            import pandas as pd
            tmpl = pd.DataFrame(
                {"smiles": ["CCO", "c1ccccc1O", "CC(=O)Oc1ccccc1C(=O)O"]}
            )
            buf_t = io.BytesIO()
            tmpl.to_csv(buf_t, index=False)
            st.download_button(
                "⬇️ Download template CSV",
                buf_t.getvalue(),
                "smiles_template.csv",
                "text/csv",
            )

            if up is not None and st.button("Predict (Batch)", type="primary"):
                try:
                    df = pd.read_csv(up)
                    if "smiles" not in df.columns:
                        st.error("CSV must contain a column named 'smiles'.")
                    else:
                        rows = [compute_props(s) for s in df["smiles"].astype(str).tolist()]
                        out = pd.DataFrame(rows)
                        bad = out[~out["valid"]]
                        good = out[out["valid"]].drop(columns=["valid"])
                        st.success(f"Computed {len(good)} molecules. Invalid: {len(bad)}.")
                        st.dataframe(good)
                        buf = io.BytesIO()
                        good.to_csv(buf, index=False)
                        st.download_button(
                            "⬇️ Download predictions (CSV)",
                            buf.getvalue(),
                            "graphmolnet_properties.csv",
                            "text/csv",
                        )
                        if len(bad):
                            with st.expander("Invalid SMILES rows"):
                                st.dataframe(bad[["smiles", "error"]])
                except Exception as e:
                    st.error(f"Batch prediction error: {e}")

       
        with subtab_single:
            st.write(
                "Enter a SMILES directly, or look it up by **compound name** via PubChem/ChEMBL."
            )

            st.session_state.setdefault("mp_candidates", [])
            st.session_state.setdefault("mp_selected", None)
            st.session_state.setdefault("mp_smiles", "")

            name_col, btn_col = st.columns([3, 1])
            with name_col:
                cmpd_name = st.text_input(
                    "Compound name (optional)",
                    value="",
                    placeholder="e.g., aspirin, ibuprofen, menthol, Dettol (chloroxylenol)",
                )
            with btn_col:
                lookup = st.button("Lookup SMILES", type="secondary")

            if lookup and cmpd_name.strip():
                src, hits, debug_msg = fetch_smiles_by_name(
                    cmpd_name.strip(), limit=10
                )
                st.session_state["mp_candidates"] = hits
                if hits:
                    st.success(f"Found {len(hits)} candidate SMILES via {src}.")
                    st.session_state["mp_selected"] = hits[0]
                    st.session_state["mp_smiles"] = hits[0]
                else:
                    st.error("No SMILES found by name.")
                    if debug_msg:
                        st.caption(f"Lookup notes: {debug_msg}")
                    st.session_state["mp_selected"] = None
                    st.session_state["mp_smiles"] = ""

           
            if st.session_state["mp_candidates"]:
                current = (
                    st.session_state.get("mp_selected")
                    or st.session_state["mp_candidates"][0]
                )
                idx = max(
                    0,
                    st.session_state["mp_candidates"].index(current)
                    if current in st.session_state["mp_candidates"]
                    else 0,
                )
                sel = st.selectbox(
                    "Select a candidate SMILES",
                    st.session_state["mp_candidates"],
                    index=idx,
                )
                apply_sel = st.button("Use selected")
                if apply_sel:
                    st.session_state["mp_selected"] = sel
                    st.session_state["mp_smiles"] = sel

            show_example = st.toggle("Show example format")
            if show_example:
                st.code("Examples:\n  CCO\n  c1ccccc1O\n  CC(=O)Oc1ccccc1C(=O)O", language="text")

            smiles = st.text_input(
                "SMILES",
                value=st.session_state.get("mp_smiles", ""),
                key="mp_smiles_box",
                placeholder="Paste or auto-filled from lookup…",
            )

            if st.button("Predict properties", type="primary"):
                s_in = smiles.strip()
                if not s_in and st.session_state.get("mp_selected"):
                    s_in = st.session_state["mp_selected"]
                if not s_in:
                    st.warning("Please enter (or look up) a SMILES.")
                else:
                    try:
                        res = compute_props(s_in)
                        if not res.get("valid", False):
                            st.error(res.get("error", "Invalid SMILES"))
                        else:
                            img = draw_mol(s_in)
                            c1, c2 = st.columns([1, 2])
                            with c1:
                                if img is not None:
                                    st.image(img, caption="Structure")
                            with c2:
                                pretty = {
                                    "SMILES": res["smiles"],
                                    "Molecular Weight (MolWt)": res["MolWt"],
                                    "Octanol/Water Partition Coefficient (LogP)": res["LogP"],
                                    "Topological Polar Surface Area (TPSA)": res["TPSA"],
                                    "Hydrogen Bond Acceptors (HBA)": res["HBA"],
                                    "Hydrogen Bond Donors (HBD)": res["HBD"],
                                    "Rotatable Bonds": res["RotBonds"],
                                    "Ring Count": res["Rings"],
                                    "Fraction sp3 Carbons (FracSP3)": res["FracSP3"],
                                    "Drug-likeness (QED)": res["QED"],
                                    "Estimated Solubility (logS, ESOL heuristic)": res["logS_ESOL"],
                                    "Solubility Class": res["SolubilityClass"],
                                    "Lipinski Rule-of-5 Violations": res["LipinskiViolations"],
                                    "Veber Criteria Pass (TPSA ≤ 140 & RotB ≤ 10)": res["VeberPass"],
                                    "Structural Alerts (PAINS/Brenk) Count": res["ToxAlerts"],
                                    "Alert Names (first 10)": res["AlertNames"],
                                    "Overall Risk Bucket": res["OverallRisk"],
                                }
                                st.json(pretty)

                            st.write("**Metric glossary**")
                            st.markdown(
                                """
- **QED** — *Quantitative Estimate of Drug-likeness* (0–1; higher is better).
- **logS (ESOL heuristic)** — approximate aqueous solubility (log10 mol/L).
- **LogP** — octanol/water partition coefficient (Crippen).
- **TPSA** — *Topological Polar Surface Area* (Å²).
- **HBA/HBD** — *Hydrogen Bond Acceptors/Donors*.
- **Lipinski Rule-of-5** — checks MW, LogP, HBD, HBA (≤ 1–0 violations desired).
- **Veber criteria** — TPSA ≤ 140 Å² and Rotatable Bonds ≤ 10.
- **PAINS/Brenk alerts** — structural motifs linked to frequent hitters/toxicity.
- **Overall Risk** — simple bucket from alerts, LogP, and Lipinski violations.
                                """
                            )
                    except Exception as e:
                        st.error(f"SMILES prediction error: {e}")
