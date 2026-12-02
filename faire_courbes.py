"""
Génère les 3 graphiques de la présentation à partir du fichier de prédictions
créé par evaluer_test_perso.py (une ligne par photo).

Lancement (depuis le dossier du projet, venv activé) :
    python faire_courbes.py
Options :
    python faire_courbes.py --csv resultats_test/predictions_model_robuste.csv --sortie resultats_test/courbes

Les images PNG sont enregistrées dans le dossier de sortie.
Si besoin : python -m pip install pandas matplotlib
"""
import argparse
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--csv", default="resultats_test/predictions_model_robuste.csv")
ap.add_argument("--sortie", default="resultats_test/courbes")
args = ap.parse_args()

BLUE, PINK, NAVY, GREY = "#1D4ED8", "#DB2777", "#0B1B4D", "#5B6485"
OUT = pathlib.Path(args.sortie)
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams["axes.edgecolor"] = "#D8DEF0"

d = pd.read_csv(args.csv)
d["correct"] = d["correct"].astype(bool)
N = len(d)
print(f"{N} photos | justesse {d.correct.mean():.1%} | top 3 {d.dans_top3.astype(bool).mean():.1%}")


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, color="#E4E8F5")


# ---------- 1. Justesse par lettre ----------
lettres = sorted(d["vraie"].unique())
n = d.groupby("vraie").size().reindex(lettres)
k = d.groupby("vraie")["correct"].sum().reindex(lettres)
acc = k / n * 100
fig, ax = plt.subplots(figsize=(14, 5.5), dpi=150)
ax.bar(lettres, acc, color=[BLUE if a >= 70 else PINK for a in acc], width=0.64)
for i, (a, kk, nn) in enumerate(zip(acc, k, n)):
    ax.text(i, a + 2, f"{int(kk)}/{int(nn)}", ha="center", va="bottom", fontsize=11, color=NAVY)
ax.set_ylim(0, 120)
ax.set_yticks([0, 50, 100])
ax.set_ylabel("Justesse (%)", color=GREY)
ax.set_title(f"Justesse par lettre ({N} photos)", color=NAVY, fontweight="bold", loc="left")
style(ax)
fig.tight_layout()
fig.savefig(OUT / "1_justesse_par_lettre.png", facecolor="white")
plt.close(fig)

# ---------- 2. Justesse par tranche de confiance ----------
tranches = [(0, 50, "< 50 %"), (50, 70, "50-70 %"), (70, 90, "70-90 %"), (90, 101, "> 90 %")]
vals, cnt = [], []
for lo, hi, _ in tranches:
    m = (d.confiance_pct >= lo) & (d.confiance_pct < hi)
    cnt.append(int(m.sum()))
    vals.append(d[m].correct.mean() * 100 if m.any() else 0)
fig, ax = plt.subplots(figsize=(7, 4.6), dpi=150)
barres = ax.bar([t[2] for t in tranches], vals, color=BLUE, width=0.62)
for r, v, c in zip(barres, vals, cnt):
    ax.text(r.get_x() + r.get_width() / 2, v + 2, f"{v:.0f} %\n{c} photos", ha="center", va="bottom", fontsize=11, color=NAVY)
ax.set_ylim(0, 135)
ax.set_yticks([0, 25, 50, 75, 100])
ax.set_ylabel("Justesse (%)", color=GREY)
ax.set_xlabel("Tranche de confiance", color=GREY)
ax.set_title("Justesse par tranche de confiance", color=NAVY, fontweight="bold", loc="left")
style(ax)
fig.tight_layout()
fig.savefig(OUT / "2_justesse_par_confiance.png", facecolor="white")
plt.close(fig)

# ---------- 3. Courbe du seuil de confiance ----------
seuils = list(range(30, 100, 5))
justesse, gardees = [], []
for t in seuils:
    kept = d[d.confiance_pct >= t]
    justesse.append(kept.correct.mean() * 100 if len(kept) else float("nan"))
    gardees.append(len(kept) / N * 100)
fig, ax = plt.subplots(figsize=(7, 4.6), dpi=150)
ax.plot(seuils, justesse, "-o", color=BLUE, lw=2.4, ms=6, label="Justesse des résultats conservés")
ax.plot(seuils, gardees, "--s", color=PINK, lw=2.2, ms=6, label="Part de résultats conservés")
ax.axvline(60, color=GREY, ls=":", lw=1.5)
ax.text(58.6, ax.get_ylim()[0] + 1, "seuil 60 %", fontsize=10, color=GREY, rotation=90, va="bottom")
ax.set_xlabel("Seuil de confiance (%)", color=GREY)
ax.set_ylabel("%", color=GREY)
ax.set_title("Seuil de confiance : justesse et couverture", color=NAVY, fontweight="bold", loc="left")
ax.grid(True, color="#E4E8F5")
ax.legend(loc="lower right", fontsize=9, edgecolor="#E4E8F5")
style(ax)
fig.tight_layout()
fig.savefig(OUT / "3_courbe_seuil.png", facecolor="white")
plt.close(fig)

print("Seuil | photos gardées | justesse")
for t, j, g in zip(seuils, justesse, gardees):
    print(f"{t:>5} | {g:>13.0f} % | {j:>6.1f} %")
print(f"\nImages enregistrées dans : {OUT.resolve()}")
