"""
Reconnaissance de lettres manuscrites (majuscules et minuscules) - CNN sur EMNIST ByClass.

Base : EMNIST (Kaggle : "crawford/emnist"), fichiers
    emnist-byclass-train.csv  et  emnist-byclass-test.csv
On garde uniquement les 52 classes de lettres (A-Z puis a-z) et on retire les chiffres.

Lancement (dans un notebook Kaggle avec GPU, après avoir ajouté le dataset EMNIST) :
    !python train_ecriture.py
ou avec des chemins personnalisés :
    !python train_ecriture.py --train chemin/train.csv --test chemin/test.csv
"""
import argparse
import json
import pathlib
import string

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from tensorflow.keras import layers, models

ap = argparse.ArgumentParser()
ap.add_argument("--train", default="/kaggle/input/emnist/emnist-byclass-train.csv")
ap.add_argument("--test", default="/kaggle/input/emnist/emnist-byclass-test.csv")
ap.add_argument("--cap", type=int, default=5000, help="images max par lettre pour l'entraînement")
ap.add_argument("--epochs", type=int, default=15)
args = ap.parse_args()

for _p in (args.train, args.test):
    if not pathlib.Path(_p).exists():
        raise SystemExit(f"Fichier introuvable : {_p}\nIndiquez-le avec --train et --test (base EMNIST ByClass).")

SEED = 42
OUT = pathlib.Path("outputs")
OUT.mkdir(exist_ok=True)
tf.keras.utils.set_random_seed(SEED)

# Dans EMNIST ByClass : étiquettes 0-9 = chiffres, 10-35 = A-Z, 36-61 = a-z
CLASSES = list(string.ascii_uppercase) + list(string.ascii_lowercase)


# ------------------ 1. Chargement et prétraitement ------------------
def load_letters(path, cap=None):
    df = pd.read_csv(path, header=None, dtype=np.uint8)   # uint8 : économise la mémoire
    df = df[df[0] >= 10]                                  # on retire les chiffres
    if cap:                                               # limite par classe : plus rapide, mieux équilibré
        df = pd.concat([g.sample(min(len(g), cap), random_state=SEED) for _, g in df.groupby(0)])
    y = df[0].values.astype("int64") - 10                 # 0..51
    X = df.iloc[:, 1:].values.reshape(-1, 28, 28).transpose(0, 2, 1)   # images EMNIST stockées transposées
    return X.astype("float32")[..., None] / 255.0, y


X, y = load_letters(args.train, cap=args.cap)
X_te, y_te = load_letters(args.test)
X_tr, X_va, y_tr, y_va = train_test_split(X, y, test_size=0.10, stratify=y, random_state=SEED)
print(f"train={len(X_tr)}  val={len(X_va)}  test={len(X_te)}  classes={len(CLASSES)}")

# Vérification visuelle : les lettres doivent être droites (pas en miroir ni tournées)
fig, axes = plt.subplots(3, 8, figsize=(12, 5))
for ax, i in zip(axes.ravel(), np.random.RandomState(SEED).choice(len(X_tr), 24, replace=False)):
    ax.imshow(X_tr[i, :, :, 0], cmap="gray")
    ax.set_title(CLASSES[y_tr[i]])
    ax.axis("off")
plt.savefig(OUT / "exemples.png", dpi=120, bbox_inches="tight")
plt.close()

# ------------------ 2. Modèle : CNN avec augmentation ------------------
inputs = layers.Input((28, 28, 1))
x = layers.RandomRotation(0.06, fill_mode="constant")(inputs)
x = layers.RandomZoom(0.10, fill_mode="constant")(x)
x = layers.RandomTranslation(0.08, 0.08, fill_mode="constant")(x)
for filters in (32, 64):
    x = layers.Conv2D(filters, 3, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Conv2D(filters, 3, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D()(x)
    x = layers.Dropout(0.25)(x)
x = layers.Flatten()(x)
x = layers.Dense(256, activation="relu")(x)
x = layers.Dropout(0.4)(x)
outputs = layers.Dense(len(CLASSES), activation="softmax")(x)
model = models.Model(inputs, outputs)
model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
              loss="sparse_categorical_crossentropy", metrics=["accuracy"])

callbacks = [
    tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True),
    tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.3, patience=1),
]
h = model.fit(X_tr, y_tr, validation_data=(X_va, y_va), epochs=args.epochs,
              batch_size=256, callbacks=callbacks)

# ------------------ 3. Courbes ------------------
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
ax[0].plot(h.history["accuracy"], label="train"); ax[0].plot(h.history["val_accuracy"], label="val")
ax[0].set_title("Accuracy"); ax[0].legend()
ax[1].plot(h.history["loss"], label="train"); ax[1].plot(h.history["val_loss"], label="val")
ax[1].set_title("Loss"); ax[1].legend()
plt.savefig(OUT / "courbes_ecriture.png", dpi=150, bbox_inches="tight")
plt.close()

# ------------------ 4. Évaluation sur le jeu de TEST officiel ------------------
y_pred = np.argmax(model.predict(X_te, batch_size=512, verbose=0), axis=1)
print("\n===== RÉSULTATS SUR LE TEST (52 classes) =====")
print(classification_report(y_te, y_pred, target_names=CLASSES, digits=3, zero_division=0))

acc = (y_pred == y_te).mean()
acc_ci = ((y_pred % 26) == (y_te % 26)).mean()   # lettre correcte, sans tenir compte de la casse
print(f"Accuracy avec casse (A != a)       : {acc * 100:.1f} %")
print(f"Accuracy sans tenir compte de la casse : {acc_ci * 100:.1f} %")

# Métriques enregistrées pour le README / le rapport
metrics = {
    "accuracy_avec_casse": round(float(acc), 4),
    "accuracy_sans_casse": round(float(acc_ci), 4),
    "epoques_effectuees": len(h.history["loss"]),
    "images_train": int(len(X_tr)), "images_val": int(len(X_va)), "images_test": int(len(X_te)),
    "tensorflow": tf.__version__, "keras": tf.keras.__version__,
}
(OUT / "metrics_ecriture.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

cm = confusion_matrix(y_te, y_pred, labels=list(range(len(CLASSES))))
plt.figure(figsize=(14, 12))
sns.heatmap(cm, cmap="Blues", xticklabels=CLASSES, yticklabels=CLASSES)
plt.xlabel("Prédit"); plt.ylabel("Réel"); plt.title("Matrice de confusion - lettres EMNIST")
plt.savefig(OUT / "matrice_confusion_ecriture.png", dpi=150, bbox_inches="tight")
plt.close()

off = cm.copy()
np.fill_diagonal(off, 0)
print("\nConfusions les plus fréquentes (réel -> prédit) :")
for idx in np.argsort(off, axis=None)[::-1][:12]:
    i, j = divmod(idx, off.shape[1])
    print(f"  {CLASSES[i]} -> {CLASSES[j]} : {off[i, j]} fois")

# ------------------ 5. Sauvegarde ------------------
model.save(OUT / "ecriture.keras")
(OUT / "labels_ecriture.json").write_text(json.dumps(CLASSES), encoding="utf-8")
print("\nSauvegardé dans", OUT, ": ecriture.keras, labels_ecriture.json et metrics_ecriture.json")
