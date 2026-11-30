"""
Outils pour la reconnaissance de lettres écrites (modèle entraîné sur EMNIST).
Aucune dépendance à TensorFlow ni Streamlit : uniquement numpy et Pillow.
"""
import numpy as np
from PIL import Image, ImageFilter, ImageOps

THR = 0.3  # seuil pour décider qu'un pixel appartient au trait

# Lettres dont la majuscule et la minuscule ont la même forme (seule la taille change).
# EMNIST normalise la taille des lettres : le modèle ne peut pas les distinguer par la forme.
AMBIGUOUS = set("cfkmopsuvwxyz")


def _to_gray(img):
    """Orientation EXIF corrigée, transparence (PNG) remplacée par du blanc, puis niveaux de gris."""
    img = ImageOps.exif_transpose(img)
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        bg.alpha_composite(rgba)
        return bg.convert("L")
    return img.convert("L")


def to_ink(img):
    """Image PIL -> tableau 2D (0 à 1) : trait clair (1) sur fond sombre (0), comme EMNIST."""
    g = np.asarray(_to_gray(img), dtype="float32") / 255.0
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
        st = {"x0": xs.min(), "x1": xs.max() + 1, "y0": ys.min(), "y1": ys.max() + 1, "n": len(xs)}
        groups.append({"labels": {k}, "comps": {k: st}, "x0": st["x0"], "x1": st["x1"],
                       "y0": st["y0"], "y1": st["y1"]})
    groups.sort(key=lambda g: g["x0"])
    merged = []
    for g in groups:
        for m in merged:
            overlap = min(m["x1"], g["x1"]) - max(m["x0"], g["x0"])
            if overlap > 0.6 * min(m["x1"] - m["x0"], g["x1"] - g["x0"]):
                m["labels"] |= g["labels"]
                m["comps"].update(g["comps"])
                m["x0"], m["x1"] = min(m["x0"], g["x0"]), max(m["x1"], g["x1"])
                m["y0"], m["y1"] = min(m["y0"], g["y0"]), max(m["y1"], g["y1"])
                break
        else:
            merged.append(g)
    merged.sort(key=lambda g: g["x0"])
    return lab, merged


def _stroke_kind(lab, k):
    """Forme d'un petit tracé au-dessus d'une lettre : acute (/), grave (\\), circumflex (^) ou dot (point/autre)."""
    ys, xs = np.nonzero(lab == k)
    w, h = xs.max() - xs.min() + 1, ys.max() - ys.min() + 1
    third = max(1, h // 3)
    top, bot = xs[ys < ys.min() + third], xs[ys >= ys.max() + 1 - third]
    wt, wb = top.max() - top.min() + 1, bot.max() - bot.min() + 1
    if w >= 0.9 * h and wb >= 1.8 * wt:        # sommet étroit, pieds écartés : accent circonflexe
        return "circumflex"
    if len(xs) < 5:
        return "dot"
    cov = np.cov(xs, ys)
    ev = np.linalg.eigvalsh(cov)
    if np.sqrt(ev[1] / max(ev[0], 1e-6)) < 1.8:  # tracé rond : un point
        return "dot"
    corr = cov[0, 1] / (np.sqrt(cov[0, 0] * cov[1, 1]) + 1e-9)
    if abs(corr) < 0.35:                         # vertical ou horizontal : pas un accent
        return "dot"
    return "acute" if corr < 0 else "grave"      # y augmente vers le bas : "/" => corr < 0


def _split_accents(group, lab):
    """
    Sépare le corps de la lettre et ses accents. Renvoie (étiquettes à garder, accent ou None).
    - un petit tracé AU-DESSUS du corps, sans le toucher : accent (aigu, grave, circonflexe) ou tréma (2 points) ;
    - un petit tracé EN DESSOUS : cédille ;
    - le point d'un « i » ou la barre d'un « T » restent dans la lettre.
    """
    comps = group["comps"]
    keep = set(comps)
    if len(comps) < 2:
        return keep, None
    body_k = max(comps, key=lambda k: comps[k]["n"])
    b = comps[body_k]
    bh, bw = b["y1"] - b["y0"], b["x1"] - b["x0"]

    def small(c):                               # un accent dessiné à la main peut être presque aussi haut que la lettre
        return (c["y1"] - c["y0"]) <= 0.9 * bh and (c["x1"] - c["x0"]) <= 1.3 * bw

    others = [k for k in comps if k != body_k]
    above = [k for k in others if comps[k]["y1"] <= b["y0"] + 0.08 * bh and small(comps[k])]
    below = [k for k in others if k not in above and comps[k]["y0"] >= b["y1"] - 0.08 * bh and small(comps[k])]
    if len(above) >= 2:
        return keep - set(above), "diaeresis"
    if len(above) == 1:
        kind = _stroke_kind(lab, above[0])
        narrow = bh > 2.2 * bw                  # lettre étroite (i, j, l) : un tracé au-dessus est un point
        if kind in ("acute", "grave", "circumflex") and (not narrow or kind == "circumflex"):
            return keep - {above[0]}, kind
        return keep, None
    if len(below) == 1:
        return keep - set(below), "cedilla"
    return keep, None


_ACCENTS = {("acute", "e"): "é", ("grave", "a"): "à", ("grave", "e"): "è", ("grave", "u"): "ù",
            ("circumflex", "a"): "â", ("circumflex", "e"): "ê", ("circumflex", "i"): "î",
            ("circumflex", "o"): "ô", ("circumflex", "u"): "û",
            ("diaeresis", "e"): "ë", ("diaeresis", "i"): "ï", ("diaeresis", "u"): "ü",
            ("cedilla", "c"): "ç"}


def add_accent(letter, accent):
    """Ajoute l'accent détecté si la combinaison existe en français (é, è, à, ù, â, ê, î, ô, û, ë, ï, ü, ç)."""
    if not accent:
        return letter
    acc = _ACCENTS.get((accent, letter.lower()))
    if acc is None:
        return letter
    return acc.upper() if letter.isupper() else acc


def letters_from_ink(ink, multi=False, space_ratio=0.7):
    """
    Renvoie une liste de (image 28x28, hauteur relative de la lettre, espace_avant, accent).
    - L'image 28x28 ne contient pas l'accent (le modèle ne connaît que A-Z, a-z) ; l'accent est détecté
      par sa position et sa forme, puis ajouté avec add_accent().
    - La hauteur relative ignore l'accent (sinon un « é » paraîtrait plus grand et serait pris pour un « E »).
    - espace_avant vaut True quand l'écart avec la lettre précédente dépasse space_ratio x la hauteur
      médiane des lettres : c'est une séparation entre deux mots.
    """
    mask = ink > THR
    if not mask.any():
        return []
    lab, groups = _letter_groups(mask)
    if not groups:
        return []
    if not multi:                              # tout le dessin = une seule lettre
        one = {"labels": set().union(*[g["labels"] for g in groups]), "comps": {},
               "x0": min(g["x0"] for g in groups), "x1": max(g["x1"] for g in groups),
               "y0": min(g["y0"] for g in groups), "y1": max(g["y1"] for g in groups)}
        for g in groups:
            one["comps"].update(g["comps"])
        groups = [one]
    items = []
    for g in groups:
        keep_k, accent = _split_accents(g, lab)
        y0 = min(g["comps"][k]["y0"] for k in keep_k)
        y1 = max(g["comps"][k]["y1"] for k in keep_k)
        items.append((g, keep_k, accent, y0, y1))
    med_h = float(np.median([it[4] - it[3] for it in items]))
    out, prev = [], None
    for g, keep_k, accent, y0, y1 in items:
        keep = np.isin(lab, list(keep_k))
        space = prev is not None and (g["x0"] - prev["x1"]) > space_ratio * med_h
        out.append((to_emnist(ink * keep), (y1 - y0) / ink.shape[0], bool(space), accent))
        prev = g
    return out


def decide_case(probs, labels, rel_h=None, size_thr=0.5, k=3, force=None):
    """
    probs  : 52 probabilités (A-Z puis a-z)
    labels : liste des 52 caractères
    rel_h  : hauteur de la lettre / hauteur du canevas (None si inconnue)
    force  : None (automatique), "upper" (tout en majuscules) ou "lower" (tout en minuscules) :
             la lettre reconnue est convertie, même si l'autre casse a été dessinée
    Renvoie (lettre, confiance, top-k). La confiance est celle de la LETTRE, majuscule ou minuscule.
    """
    probs = np.asarray(probs, dtype="float64")
    n = len(probs) // 2
    p_letter = probs[:n] + probs[n:]

    def pick(i):
        up = labels[i]
        if force == "upper":                    # casse imposée : valable pour TOUTES les lettres
            return up
        if force == "lower":
            return up.lower()
        if up.lower() in AMBIGUOUS:             # même forme en majuscule et minuscule : seule la taille change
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
