"""
Évaluation du modèle des signes sur vos propres photos (test_perso/), en local.

Utilise le MÊME prétraitement que app.py (orientation EXIF, carré complété avec la couleur du fond).
Les résultats sont enregistrés dans le dossier resultats_test/ (ils ne disparaissent pas).

Lancement (depuis le dossier du projet, venv activé) :
    python evaluer_test_perso.py
Options :
    python evaluer_test_perso.py --dossier test_perso --modeles model_robuste.keras model.keras
"""
import argparse
import json
import pathlib

import numpy as np
import pandas as pd
import tensorflow as tf
from PIL import Image, ImageOps

IMG = 224
EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

ap = argparse.ArgumentParser()
ap.add_argument("--dossier", default="test_perso")
ap.add_argument("--modeles", nargs="+", default=["model_robuste.keras"])
ap.add_argument("--labels", default="labels.json")
args = ap.parse_args()

LETTRES = json.loads(pathlib.Path(args.labels).read_text(encoding="utf-8"))
OUT = pathlib.Path("resultats_test")
OUT.mkdir(exist_ok=True)


def trouver_racine(dossier):
    """Trouve le dossier qui contient directement les sous-dossiers de lettres (A, B, ...)."""
    dossier = pathlib.Path(dossier)
    for d in [dossier] + [p for p in dossier.rglob("*") if p.is_dir()]:
        if "__MACOSX" in d.parts:
            continue
        if len({p.name for p in d.iterdir() if p.is_dir()} & set(LETTRES)) >= 3:
            return d
    raise SystemExit(f"Aucun sous-dossier de lettres trouvé dans {dossier}")


def prepare_sign(img):
    """Copie de app.py : orientation corrigée, puis carré complété avec la couleur du fond."""
    img = ImageOps.exif_transpose(img).convert("RGB")
    arr = np.asarray(img)
    border = np.concatenate([arr[0], arr[-1], arr[:, 0], arr[:, -1]])
    color = tuple(int(v) for v in np.median(border, axis=0))
    return ImageOps.pad(img, (IMG, IMG), color=color)


racine = trouver_racine(args.dossier)
photos = []                                   # (vraie lettre, chemin)
for i, l in enumerate(LETTRES):
    for f in sorted((racine / l).glob("*")) if (racine / l).is_dir() else []:
        if f.suffix.lower() in EXT:
            photos.append((i, f))
if not photos:
    raise SystemExit("Aucune photo lisible (JPG/PNG). Les HEIC ne sont pas lus : convertissez-les en JPG.")
X = np.stack([np.asarray(prepare_sign(Image.open(f)), dtype="float32") for _, f in photos])
y = np.array([i for i, _ in photos])
print(f"Dossier : {racine} | {len(photos)} photos | {len(set(y))} lettres")

rapport = []
for nom in args.modeles:
    if not pathlib.Path(nom).exists():
        print(f"\n[{nom}] introuvable, ignoré.")
        continue
    modele = tf.keras.models.load_model(nom)
    P = modele.predict(X, batch_size=32, verbose=0)
    pred = P.argmax(1)
    conf = P.max(1) * 100
    ok = pred == y
    top3 = np.array([y[k] in np.argsort(P[k])[-3:] for k in range(len(y))])

    lignes = [f"=== {nom} ===",
              f"{len(y)} photos | accuracy {ok.mean():.1%} ({ok.sum()}/{len(y)}) | "
              f"bonne lettre dans le top 3 : {top3.mean():.1%}"]

    # Accuracy par tranche de confiance (test de confiance de la fiche, section 12.3)
    lignes.append("\nAccuracy par tranche de confiance :")
    for lo, hi in [(0, 50), (50, 70), (70, 90), (90, 101)]:
        m = (conf >= lo) & (conf < hi)
        if m.any():
            lignes.append(f"  {lo:>3}-{min(hi, 100):<3} % : {m.sum():>3} photos | accuracy {ok[m].mean():.1%}")

    # Résultats par lettre
    lignes.append("\nPar lettre (justes / total) :")
    par_lettre = [f"{LETTRES[i]}:{int(ok[y == i].sum())}/{int((y == i).sum())}"
                  for i in sorted(set(y))]
    lignes.append("  " + "  ".join(par_lettre))

    err = [(LETTRES[y[k]], LETTRES[pred[k]]) for k in range(len(y)) if not ok[k]]
    lignes.append(f"\nErreurs (vraie, prédite) : {err}")

    texte = "\n".join(lignes)
    print("\n" + texte)
    rapport.append(texte)

    tag = pathlib.Path(nom).stem
    pd.DataFrame({
        "fichier": [str(f.relative_to(racine)) for _, f in photos],
        "vraie": [LETTRES[i] for i in y],
        "predite": [LETTRES[i] for i in pred],
        "confiance_pct": conf.round(1),
        "correct": ok,
        "dans_top3": top3,
    }).to_csv(OUT / f"predictions_{tag}.csv", index=False, encoding="utf-8-sig")

(OUT / "rapport_test_perso.txt").write_text("\n\n".join(rapport), encoding="utf-8")
print(f"\nRésultats enregistrés dans le dossier : {OUT.resolve()}")
