"""
Crée resultats_signes.json (lu par app.py pour afficher les chiffres mesurés)
à partir du fichier de prédictions créé par evaluer_test_perso.py.

Lancement (depuis le dossier du projet, venv activé) :
    python faire_resultats_signes.py
Option : python faire_resultats_signes.py --csv resultats_test/predictions_model_robuste.csv

Ensuite, redémarrez l'application (Ctrl+C puis python -m streamlit run app.py) :
les textes de la page « À propos > La confiance » et le message sous chaque résultat suivent ces chiffres.
"""
import argparse
import json
import pathlib

import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--csv", default="resultats_test/predictions_model_robuste.csv")
ap.add_argument("--sortie", default="resultats_signes.json")
args = ap.parse_args()

d = pd.read_csv(args.csv)
d["correct"] = d["correct"].astype(bool)
d["dans_top3"] = d["dans_top3"].astype(bool)

tranches = [(0, 50, "< 50 %"), (50, 70, "50-70 %"), (70, 90, "70-90 %"), (90, 101, "> 90 %")]
par_tranche = []
for lo, hi, nom in tranches:
    m = (d.confiance_pct >= lo) & (d.confiance_pct < hi)
    par_tranche.append([nom, int(m.sum()), round(float(d[m].correct.mean() * 100), 1) if m.any() else 0.0])

# Courbe du seuil : pour chaque seuil, justesse des photos gardées et part de photos gardées (en %)
courbe_seuil = []
for t in range(30, 100, 5):
    gardees = d[d.confiance_pct >= t]
    if len(gardees):
        courbe_seuil.append([t, round(float(gardees.correct.mean() * 100), 1), round(len(gardees) / len(d) * 100, 1)])

resultats = {
    "photos": int(len(d)),
    "accuracy": round(float(d.correct.mean()), 4),
    "top3": round(float(d.dans_top3.mean()), 4),
    "erreurs": [[r.vraie, r.predite] for r in d[~d.correct].itertuples()],
    "par_tranche": par_tranche,
    "par_lettre": {l: round(float(g.correct.mean()), 3) for l, g in d.groupby("vraie")},
    "courbe_seuil": courbe_seuil,          # [seuil, justesse %, part gardée %]
}
pathlib.Path(args.sortie).write_text(json.dumps(resultats, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"{args.sortie} écrit : {resultats['photos']} photos, justesse {resultats['accuracy']:.1%}, top 3 {resultats['top3']:.1%}")
for nom, n, a in par_tranche:
    print(f"  {nom:>8} : {n:>3} photos, justesse {a} %")
