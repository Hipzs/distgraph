"""Lecture et vérification des matrices de covariance."""
from __future__ import annotations

import io
from pathlib import Path

import numpy as np


def parse_number(text):
    """« 0.5 », « 1+2j » ou « 1+2i »."""
    s = str(text).strip().replace(" ", "").replace("−", "-").replace("i", "j")
    try:
        z = complex(s)
    except ValueError:
        raise ValueError(f"« {text} » n'est pas un nombre.") from None
    if not np.isfinite(z):
        raise ValueError(f"« {text} » n'est pas un nombre fini.")
    return z


def as_matrix(rows):
    """Tableau 2D réel, ou complexe si au moins une valeur l'est."""
    if len({len(r) for r in rows}) > 1:
        raise ValueError("Les lignes de la matrice n'ont pas toutes la même longueur.")
    m = np.array([[parse_number(c) for c in r] for r in rows], complex)
    return m if m.imag.any() else m.real


def parse_matrix(data: bytes, name=""):
    """Contenu d'un fichier .npy ou CSV (virgule, point-virgule, tabulation ou espaces)."""
    if name.lower().endswith(".npy") or data[:6] == b"\x93NUMPY":
        m = np.load(io.BytesIO(data), allow_pickle=False)
        if m.ndim != 2 or m.dtype.kind not in "biufc":
            raise ValueError("Le fichier .npy doit contenir un tableau 2D de nombres.")
        m = m.astype(complex if m.dtype.kind == "c" else float)
        if not np.isfinite(m).all():
            raise ValueError("La matrice contient des valeurs manquantes ou infinies.")
        return m
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise ValueError("Fichier illisible : CSV ou .npy attendu.") from None
    rows = []
    for line in filter(str.strip, text.splitlines()):
        if ";" in line:
            cells = line.replace(",", ".").split(";")
        elif "\t" in line:
            cells = line.split("\t")
        else:
            cells = line.split(",") if "," in line else line.split()
        rows.append(cells)
    if not rows:
        raise ValueError("Fichier vide.")
    return as_matrix(rows)


def load_matrix(path):
    path = Path(path)
    return parse_matrix(path.read_bytes(), path.name)


def check_covariance(cov, allow_complex):
    """Rend (matrice symétrisée, racine L telle que L·Lᴴ = cov)."""
    cov = np.array(cov)
    if cov.ndim != 2 or cov.shape[0] != cov.shape[1] or not cov.size:
        raise ValueError(f"La covariance doit être carrée (reçu : {' × '.join(map(str, cov.shape))}).")
    if cov.dtype.kind == "c" and not allow_complex:
        if cov.imag.any():
            raise ValueError("Une covariance complexe demande un vecteur complexe.")
        cov = cov.real
    cov = cov.astype(complex if cov.dtype.kind == "c" else float)
    if not np.isfinite(cov).all():
        raise ValueError("La covariance contient des valeurs manquantes ou infinies.")
    scale = np.abs(cov).max()
    gap = np.abs(cov - cov.conj().T)
    if gap.max() > 1e-6 * scale:
        i, j = np.unravel_index(gap.argmax(), gap.shape)
        kind = "hermitienne" if cov.dtype.kind == "c" else "symétrique"
        raise ValueError(f"La covariance n'est pas {kind} : voir les cases ({i + 1}, {j + 1}) et ({j + 1}, {i + 1}).")
    cov = (cov + cov.conj().T) / 2
    w, v = np.linalg.eigh(cov)
    if w[-1] <= 0 or w[0] < -1e-6 * w[-1]:
        raise ValueError("Covariance impossible : une combinaison des composantes aurait une variance "
                         f"négative ou nulle partout (plus petite valeur propre : {w[0]:.3g}).")
    return cov, v * np.sqrt(np.maximum(w, 0))
