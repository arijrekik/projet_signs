# SignLens

Application web (Streamlit) qui reconnaît :

- une **lettre de la langue des signes (A-Z)** à partir d'une photo de main (import ou webcam) ;
- une ou plusieurs **lettres écrites à la main** (majuscules et minuscules), dessinées sur un canevas ou importées.

L'utilisateur construit ensuite un texte lettre par lettre (ajouter, espace, retour arrière, effacer), avec des
**suggestions de mots** et un export `.txt`. En mode écriture, les **espaces entre les mots** d'une phrase écrite sont détectés.

> **Important** : aucun modèle ne prédit de mots entiers. Les mots et phrases sont composés lettre par lettre.
> En mode écriture, un mot dessiné est découpé en lettres, chacune est reconnue, puis l'ensemble est concaténé.
> Il n'y a ni dictionnaire ni correction orthographique.

## Installation et lancement

```bash
python -m venv .venv
source .venv/bin/activate        # Windows : .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

## Structure

| Fichier | Rôle |
|---|---|
| `app.py` | Interface Streamlit, prédictions, état de session, historique |
| `mots.py` / `mots.txt` | Suggestions de mots (liste modifiable, accents ignorés) |
| `ecriture.py` | Prétraitement de l'écriture (segmentation, format EMNIST, choix majuscule/minuscule) |
| `train_ecriture.py` | Entraînement du CNN écriture (EMNIST ByClass) |
| `evaluer_perso.py` | Évaluation du modèle des signes sur vos propres photos |
| `model_robuste.keras` | Modèle signes utilisé en priorité |
| `model.keras` | Modèle signes (version 1, repli) |
| `ecriture.keras` | Modèle écriture (52 classes) |
| `labels.json` / `labels_ecriture.json` | 26 classes (A-Z) / 52 classes (A-Z puis a-z) |

## Modèles

- **Signes** : MobileNetV2 (transfert d'apprentissage), entrée 224×224, 26 classes.
- **Écriture** : CNN entraîné de zéro sur EMNIST ByClass (chiffres retirés), entrée 28×28, 52 classes.

## Résultats (à compléter)

| Modèle | Accuracy test | Remarque |
|---|---|---|
| Signes (`model_robuste.keras`) | _à renseigner_ | sur votre jeu de test / `evaluer_perso.py` |
| Écriture (avec casse) | _à renseigner_ | `outputs/metrics_ecriture.json` |
| Écriture (sans casse) | _à renseigner_ | `outputs/metrics_ecriture.json` |

Ajoutez ici la matrice de confusion (`outputs/matrice_confusion_ecriture.png`) et les courbes d'entraînement.

## Évaluer sur vos photos

```bash
# test_perso/H/*.jpg, test_perso/S/*.jpg ... (nom du dossier = lettre)
python evaluer_perso.py                      # utilise model_robuste.keras
python evaluer_perso.py --model model.keras  # comparer avec la v1
```

## Limites

- Écriture en lettres d'imprimerie uniquement (pas de cursive), sans accents.
- Casse des lettres ambiguës (c, f, k, m, o, p, s, u, v, w, x, y, z) déduite de la hauteur du tracé, pas de la forme.
- Signes : fond uni, bonne lumière et main centrée recommandés.
- **J et Z** sont des gestes en mouvement : une photo fixe ne peut pas les représenter fidèlement.
- La webcam prend une photo, ce n'est pas de la reconnaissance vidéo en temps réel.
- Les suggestions viennent d'une petite liste (`mots.txt`) : ce n'est pas un correcteur orthographique.
- Dataset et script d'entraînement du modèle des signes non inclus dans ce dépôt.

## Pistes d'amélioration

- Détection de la main (MediaPipe) avant classification, pour être robuste au fond.
- Reconnaissance vidéo en temps réel.
- Dictionnaire / correcteur pour suggérer des mots.
