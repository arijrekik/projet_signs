"""
Évalue le modèle des signes (model.keras) sur VOS photos, avec trois façons de préparer l'image.

Rangez vos photos ainsi (le nom du dossier = la vraie lettre) :
    test_perso/H/photo1.jpg  photo2.jpg ...
    test_perso/S/photo1.jpg  ...
    test_perso/O/...

Lancement, dans le dossier signlens, avec le venv activé :
    python evaluer_perso.py
"""
import json
import pathlib

import numpy as np
import tensorflow as tf
from PIL import Image, ImageOps

IMG = 224
EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
root = pathlib.Path("test_perso")

model = tf.keras.models.load_model("model.keras")
labels = json.load(open("labels.json", encoding="utf-8"))


def charger(path):
    return ImageOps.exif_transpose(Image.open(path)).convert("RGB")


def etirer(img):          # redimensionne sans recadrer (déforme si l'image n'est pas carrée)
    return img.resize((IMG, IMG))


def recadrer(img):        # recadre au centre en carré (peut couper la main)
    return ImageOps.fit(img, (IMG, IMG))


def marges(img):          # ajoute des marges de la couleur du fond (méthode actuelle de l'application)
    arr = np.asarray(img)
    border = np.concatenate([arr[0], arr[-1], arr[:, 0], arr[:, -1]])
    color = tuple(int(v) for v in np.median(border, axis=0))
    return ImageOps.pad(img, (IMG, IMG), color=color)


METHODES = {"étirer": etirer, "recadrer": recadrer, "marges (application)": marges}

files, truth = [], []
if root.exists():
    for d in sorted(root.iterdir()):
        if d.is_dir() and d.name in labels:
            for p in sorted(d.iterdir()):
                if p.suffix.lower() in EXTS:
                    files.append(p)
                    truth.append(labels.index(d.name))
if not files:
    raise SystemExit("Aucune photo trouvée : créez test_perso/H, test_perso/S... et mettez-y vos images.")

truth = np.array(truth)
images = [charger(p) for p in files]
print(f"{len(files)} photos, lettres testées : {sorted({labels[t] for t in truth})}")

for nom, fn in METHODES.items():
    X = np.stack([np.asarray(fn(im), dtype="float32") for im in images])
    probs = model.predict(X, verbose=0)
    pred = probs.argmax(axis=1)
    top3 = np.argsort(probs, axis=1)[:, -3:]
    print(f"\n=== Préparation de l'image : {nom} ===")
    print(f"Accuracy : {(pred == truth).mean() * 100:.1f} %  ({int((pred == truth).sum())}/{len(truth)})")
    print(f"Bonne lettre dans le top 3 : {(top3 == truth[:, None]).any(axis=1).mean() * 100:.1f} %")
    for t in sorted(set(truth)):
        m = truth == t
        print(f"  {labels[t]} : {int((pred[m] == t).sum())}/{int(m.sum())} correctes")
    for f, t, p, conf in zip(files, truth, pred, probs.max(axis=1)):
        if t != p:
            print(f"    erreur {f.name} : vrai={labels[t]}  prédit={labels[p]} ({conf * 100:.0f} %)")
