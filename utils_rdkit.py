# edgewise/utils_rdkit.py
from __future__ import annotations
from typing import List, Tuple, Optional

# Try to import RDKit; keep a flag so callers can check.
try:
    from rdkit import Chem
    from rdkit.Chem import AllChem, QED, rdMolDescriptors, Descriptors
    from rdkit.Chem.FilterCatalog import FilterCatalog, FilterCatalogParams
    RDKIT_OK = True
except Exception:
    Chem = AllChem = QED = rdMolDescriptors = Descriptors = None  # type: ignore
    FilterCatalog = FilterCatalogParams = None  # type: ignore
    RDKIT_OK = False

def ensure_rdkit() -> None:
    if not RDKIT_OK:
        raise ImportError(
            "RDKit is not installed. Install it to enable Design / Active-Learn tabs."
        )

def smiles_to_mol(s: str):
    ensure_rdkit()
    m = Chem.MolFromSmiles(s)
    if m is None:
        return None
    m = Chem.AddHs(m)
    AllChem.EmbedMolecule(m, AllChem.ETKDGv3(), randomSeed=42)
    Chem.SanitizeMol(m)
    return m

def mol_to_smiles(m) -> str:
    ensure_rdkit()
    m2 = Chem.RemoveHs(m)
    return Chem.MolToSmiles(m2)

def qed_sa(smiles: str) -> Tuple[Optional[float], Optional[float]]:
    ensure_rdkit()
    m = Chem.MolFromSmiles(smiles)
    if m is None:
        return None, None
    try:
        sa = rdMolDescriptors.CalcSyntheticAccessiblityScore(m)  # rdkit-pypi & most conda builds
    except Exception:
        sa = None
    try:
        q = QED.qed(m)
    except Exception:
        q = None
    return q, sa

def passes_lipinski(smiles: str) -> bool:
    ensure_rdkit()
    m = Chem.MolFromSmiles(smiles)
    if m is None:
        return False
    mw = Descriptors.MolWt(m)
    logp = Descriptors.MolLogP(m)
    hbd = rdMolDescriptors.CalcNumHBD(m)
    hba = rdMolDescriptors.CalcNumHBA(m)
    return (mw <= 500) and (logp <= 5) and (hbd <= 5) and (hba <= 10)

def has_pains(smiles: str) -> bool:
    ensure_rdkit()
    params = FilterCatalogParams()
    params.AddCatalog(FilterCatalogParams.FilterCatalogs.PAINS_A)
    params.AddCatalog(FilterCatalogParams.FilterCatalogs.PAINS_B)
    params.AddCatalog(FilterCatalogParams.FilterCatalogs.PAINS_C)
    catalog = FilterCatalog(params)
    m = Chem.MolFromSmiles(smiles)
    if m is None:
        return True
    return catalog.HasMatch(m)

def simple_edits(smiles: str) -> List[str]:
    """Small local edits for toy design search."""
    ensure_rdkit()
    m = Chem.MolFromSmiles(smiles)
    if m is None:
        return []

    res = set()
    for atom in m.GetAtoms():
        if atom.GetSymbol() == "C":
            for hal in ["F", "Cl", "Br"]:
                em = Chem.RWMol(m)
                idx = atom.GetIdx()
                new = em.AddAtom(Chem.Atom(hal))
                em.AddBond(idx, new, Chem.BondType.SINGLE)
                res.add(Chem.MolToSmiles(em, canonical=True))

    Chem.SanitizeMol(m)
    res.add(Chem.MolToSmiles(m, canonical=True))
    return list(res)
