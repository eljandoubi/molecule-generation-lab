"""RDKit and SELFIES helpers: parsing, canonical forms, properties, fingerprints."""

from __future__ import annotations

import numpy as np
import selfies as sf
from rdkit import Chem, RDLogger
from rdkit.Chem import QED, Crippen, rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")

_MORGAN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)


def parse_molecule(smiles: str) -> Chem.Mol | None:
    """Return the molecule when RDKit parses the string to at least one atom."""
    if not smiles:
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetNumAtoms() == 0:
        return None
    return mol


def canonical_smiles(smiles: str) -> str | None:
    """Canonical isomeric SMILES of a valid string, None for an invalid one."""
    mol = parse_molecule(smiles)
    return None if mol is None else Chem.MolToSmiles(mol)


def smiles_to_selfies(smiles: str) -> str | None:
    """SELFIES string of a SMILES string, None when the encoder refuses it."""
    try:
        return sf.encoder(smiles)
    except sf.EncoderError:
        return None


def selfies_to_smiles(text: str) -> str | None:
    """SMILES string of a SELFIES string, None when the decoder refuses it."""
    try:
        return sf.decoder(text)
    except sf.DecoderError:
        return None


def crippen_logp(mol: Chem.Mol) -> float:
    """Wildman-Crippen logP computed by RDKit."""
    return float(Crippen.MolLogP(mol))


def qed_score(mol: Chem.Mol) -> float:
    """Quantitative estimate of drug-likeness computed by RDKit."""
    return float(QED.qed(mol))


def murcko_scaffold(mol: Chem.Mol) -> str | None:
    """Bemis-Murcko scaffold as non-isomeric SMILES, None without a ring."""
    scaffold = MurckoScaffold.GetScaffoldForMol(mol)
    if scaffold.GetRingInfo().NumRings() == 0:
        return None
    return Chem.MolToSmiles(scaffold, isomericSmiles=False)


def morgan_bits(mol: Chem.Mol) -> np.ndarray:
    """Morgan fingerprint of radius 2 folded to 1024 bits, as a 0 or 1 array."""
    return _MORGAN.GetFingerprintAsNumPy(mol)
