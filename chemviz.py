# edgewise/chemviz.py
from typing import Dict, List, Optional, Tuple
try:
    from rdkit import Chem
    from rdkit.Chem import Descriptors, Crippen, rdMolDescriptors, QED, Draw, FilterCatalog, FilterCatalogParams
    RDOK = True
except Exception:
    RDOK = False
    Chem = Descriptors = Crippen = rdMolDescriptors = QED = Draw = FilterCatalog = FilterCatalogParams = None

def rdkit_available() -> bool:
    return RDOK

def _pains_brenk_matches(mol) -> Tuple[List[int], List[int]]:
    """Return atom indices participating in PAINS and Brenk alerts."""
    pains_atoms, brenk_atoms = set(), set()
    if not RDOK or mol is None:
        return [], []
    # PAINS
    p = FilterCatalogParams()
    p.AddCatalog(FilterCatalogParams.FilterCatalogs.PAINS_A)
    p.AddCatalog(FilterCatalogParams.FilterCatalogs.PAINS_B)
    p.AddCatalog(FilterCatalogParams.FilterCatalogs.PAINS_C)
    pains = FilterCatalog(p)
    e = pains.getFilterMatches(mol)
    for match in e:
        for m in match.GetAtomIds():
            pains_atoms.update(m)
    # Brenk
    bp = FilterCatalogParams()
    bp.AddCatalog(FilterCatalogParams.FilterCatalogs.BRENK)
    br = FilterCatalog(bp)
    e2 = br.getFilterMatches(mol)
    for match in e2:
        for m in match.GetAtomIds():
            brenk_atoms.update(m)
    return sorted(pains_atoms), sorted(brenk_atoms)

def _lipinski(mw, logp, hbd, hba) -> bool:
    return (mw <= 500) and (logp <= 5) and (hbd <= 5) and (hba <= 10)

def _rough_solubility_class(logp: float, tpsa: float, mw: float) -> str:
    """
    Very rough heuristic for presentational purposes only.
    """
    if (tpsa >= 90 and mw <= 450) or logp <= 0.5:
        return "High (heuristic)"
    if logp >= 3.0 and tpsa < 60:
        return "Low (heuristic)"
    return "Moderate (heuristic)"

def compute_props(smiles: str) -> Dict:
    if not RDOK:
        raise RuntimeError("RDKit not available")
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError("Invalid SMILES")

    mw   = Descriptors.MolWt(mol)
    logp = float(Crippen.MolLogP(mol))
    tpsa = float(rdMolDescriptors.CalcTPSA(mol))
    hbd  = int(rdMolDescriptors.CalcNumHBD(mol))
    hba  = int(rdMolDescriptors.CalcNumHBA(mol))
    rot  = int(rdMolDescriptors.CalcNumRotatableBonds(mol))
    rings = int(rdMolDescriptors.CalcNumRings(mol))
    try:
        qed  = float(QED.qed(mol))
    except Exception:
        qed = None

    try:
        # May not exist in some builds; handle gracefully
        sa = float(rdMolDescriptors.CalcSyntheticAccessiblityScore(mol))  # type: ignore
    except Exception:
        sa = None

    pains_atoms, brenk_atoms = _pains_brenk_matches(mol)
    props = {
        "MW": round(mw, 2),
        "logP": round(logp, 2),
        "TPSA": round(tpsa, 1),
        "HBD": hbd,
        "HBA": hba,
        "RotatableBonds": rot,
        "Rings": rings,
        "QED": None if qed is None else round(qed, 3),
        "SA_Score": sa if sa is None else round(sa, 2),
        "Lipinski_Pass": _lipinski(mw, logp, hbd, hba),
        "PAINS_alert_atoms": len(set(pains_atoms)),
        "Brenk_alert_atoms": len(set(brenk_atoms)),
        "Heuristic_Solubility": _rough_solubility_class(logp, tpsa, mw),
    }
    return props

def draw_mol(smiles: str, highlight_atoms: Optional[List[int]] = None, size=(480, 360)):
    if not RDOK:
        raise RuntimeError("RDKit not available")
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError("Invalid SMILES")
    mol = Chem.AddHs(mol)
    Chem.AllChem.EmbedMolecule(mol, Chem.AllChem.ETKDGv3(), randomSeed=42)
    mol = Chem.RemoveHs(mol)
    highlight_atoms = highlight_atoms or []
    return Draw.MolToImage(mol, size=size, highlightAtoms=highlight_atoms)
