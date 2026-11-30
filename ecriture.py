"""
Outils pour la reconnaissance de lettres écrites (modèle entraîné sur EMNIST).
Aucune dépendance à TensorFlow ni Streamlit : uniquement numpy et Pillow.
"""
import numpy as np
from PIL import Image, ImageFilter

THR = 0.3  # seuil pour décider qu'un pixel appartient au trait

# Lettres dont la majuscule et la minuscule ont la même forme (seule la taille change).
# EMNIST normalise la taille des lettres : le modèle ne peut pas les distinguer par la forme.
AMBIGUOUS = set("cfkmopsuvwxyz")


def to_ink(img):
    """Image PIL -> tableau 2D (0 à 1) : trait clair (1) sur fond sombre (0), comme EMNIST."""
    g = np.asarray(img.convert("L"), dtype="float32") / 255.0
    if np.median(g) > 0.5:          # fond clair (feuille, canevas blanc) : on inverse
        g = 1.0 - g
    g = np.clip(g - np.median(g), 0, None)
    return g / (g.max() + 1e-6)


def to_emnist(ink):
    """Recadre une lettre, la centre dans un carré avec marge, la réduit en 28x28 (format EMNIST)."""
    ys, xs = np.where(ink > THR)
    if len(xs) == 0:
        return None
    crop = ink[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = crop.shape
    s = max(h, w)
    m = int(round(s * 2 / 24))      # marge de 2 pixels sur 28, comme dans EMNIST
    canvas = np.zeros((s + 2 * m, s + 2 * m), dtype="float32")
    oy, ox = m + (s - h) // 2, m + (s - w) // 2
    canvas[oy:oy + h, ox:ox + w] = crop
    im = Image.fromarray((canvas * 255).astype("uint8")).resize((28, 28), Image.LANCZOS)
    im = im.filter(ImageFilter.GaussianBlur(0.6))
    return np.asarray(im, dtype="float32") / 255.0


def _label(mask):
    """Formes connectées (8 voisins) d'un masque booléen. Calculé sur une version réduite pour rester rapide."""
    h, w = mask.shape
    f = max(1, max(h, w) // 160)
    H, W = -(-h // f), -(-w // f)
    pad = np.zeros((H * f, W * f), dtype=bool)
    pad[:h, :w] = mask
    small = pad.reshape(H, f, W, f).any(axis=(1, 3))
    lab = np.zeros((H, W), dtype=int)
    n = 0
    for sy, sx in zip(*np.nonzero(small)):
        if lab[sy, sx]:
            continue
        n += 1
        lab[sy, sx] = n
        stack = [(sy, sx)]
        while stack:
            y, x = stack.pop()
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    ny, nx = y + dy, x + dx
                    if 0 <= ny < H and 0 <= nx < W and small[ny, nx] and not lab[ny, nx]:
                        lab[ny, nx] = n
                        stack.append((ny, nx))
    full = np.repeat(np.repeat(lab, f, axis=0), f, axis=1)[:h, :w]
    return full * mask, n


def _letter_groups(mask):
    """
    Regroupe les formes en lettres, de gauche à droite.
    Une forme qui se trouve au-dessus ou en dessous d'une autre (point d'un i, barre d'un T) est rattachée à elle.
    Des lettres voisines dont les boîtes se chevauchent à peine (S et Y) restent séparées.
    """
    lab, n = _label(mask)
    groups = []
    for k in range(1, n + 1):
        ys, xs = np.nonzero(lab == k)
        if len(xs) < 15:                       # ignore les petites taches
            continue
        groups.append({"labels": {k}, "x0": xs.min(), "x1": xs.max() + 1, "y0": ys.min(), "y1": ys.max() + 1})
    groups.sort(key=lambda g: g["x0"])
    merged = []
    for g in groups:
        for m in merged:
            overlap = min(m["x1"], g["x1"]) - max(m["x0"], g["x0"])
            if overlap > 0.6 * min(m["x1"] - m["x0"], g["x1"] - g["x0"]):
                m["labels"] |= g["labels"]
                m["x0"], m["x1"] = min(m["x0"], g["x0"]), max(m["x1"], g["x1"])
                m["y0"], m["y1"] = min(m["y0"], g["y0"]), max(m["y1"], g["y1"])
                break
        else:
            merged.append(g)
    merged.sort(key=lambda g: g["x0"])
    return lab, merged


def letters_from_ink(ink, multi=False):
    """Renvoie une liste de (image 28x28, hauteur relative de la lettre)."""
    mask = ink > THR
    if not mask.any():
        return []
    if not multi:                              # tout le dessin = une seule lettre
        rows = np.where(mask.any(axis=1))[0]
        return [(to_emnist(ink), (rows.max() - rows.min() + 1) / ink.shape[0])]
    lab, groups = _letter_groups(mask)
    out = []
    for g in groups:
        keep = np.isin(lab, list(g["labels"]))
        out.append((to_emnist(ink * keep), (g["y1"] - g["y0"]) / ink.shape[0]))
    return out


def decide_case(probs, labels, rel_h=None, size_thr=0.5, k=3, force=None):
    """
    probs  : 52 probabilités (A-Z puis a-z)
    labels : liste des 52 caractères
    rel_h  : hauteur de la lettre / hauteur du canevas (None si inconnue)
    force  : None (selon la taille), "upper" (toujours majuscule) ou "lower" (toujours minuscule)
             pour les lettres à forme identique (c, o, s, u, v, w, x, y, z...)
    Renvoie (lettre, confiance, top-k). La confiance est celle de la LETTRE, majuscule ou minuscule.
    """
    probs = np.asarray(probs, dtype="float64")
    n = len(probs) // 2
    p_letter = probs[:n] + probs[n:]

    def pick(i):
        up = labels[i]
        if up.lower() in AMBIGUOUS:             # même forme en majuscule et minuscule : seule la taille change
            if force == "upper":
                return up
            if force == "lower":
                return up.lower()
            if rel_h is not None:
                return up if rel_h >= size_thr else up.lower()
        return up if probs[i] >= probs[n + i] else up.lower()

    order = np.argsort(p_letter)[::-1][:k]
    top = [(pick(i), float(p_letter[i])) for i in order]
    return top[0][0], top[0][1], top


def to_model_input(x28, size=224):
    """Lettre 28x28 (0 à 1) -> tableau (size, size, 3) en 0..255, comme pendant l'entraînement du modèle unifié."""
    im = Image.fromarray((np.asarray(x28) * 255).astype("uint8")).resize((size, size), Image.BILINEAR)
    return np.repeat(np.asarray(im, dtype="float32")[..., None], 3, axis=2)
