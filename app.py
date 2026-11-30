"""
SignLens - Lecture de la langue des signes (photo de main) et de l'écriture manuscrite (dessin).

Fichiers requis dans le même dossier :
    app.py, ecriture.py
    model.keras + labels.json                    (modèle langue des signes)
    ecriture.keras + labels_ecriture.json        (modèle écriture manuscrite)
Lancement : streamlit run app.py
"""
import json
import pathlib
from datetime import datetime

import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps

from ecriture import decide_case, letters_from_ink, to_ink, to_model_input

try:  # le dessin est optionnel
    from streamlit_drawable_canvas import st_canvas
    CANVAS_OK = True
except Exception:
    CANVAS_OK = False

APP_NAME = "SignLens"
IMG_SIZE = 224
BASE = pathlib.Path(__file__).parent
MODE_SIGN, MODE_WRITE = "🤟 Langue des signes (photo)", "✏️ Écriture manuscrite (dessin)"

st.set_page_config(page_title=f"{APP_NAME}", page_icon="🤟", layout="wide")
st.markdown("""
<style>
.hero{background:linear-gradient(135deg,#6C5CE7 0%,#00B8D9 100%);padding:1.6rem 2rem;
      border-radius:18px;color:#fff;margin-bottom:1.2rem}
.hero-title{font-size:2.4rem;font-weight:800;letter-spacing:.5px}
.hero-sub{opacity:.95;font-size:1.05rem;margin-top:.2rem}
.card{border:1px solid rgba(128,128,128,.28);border-radius:16px;padding:1.2rem 1.4rem;
      background:rgba(128,128,128,.07)}
.letter{font-weight:800;line-height:1.1;background:linear-gradient(135deg,#6C5CE7,#00B8D9);
        -webkit-background-clip:text;background-clip:text;-webkit-text-fill-color:transparent}
.conf{font-size:1.15rem;font-weight:600}
.row{display:flex;align-items:center;gap:.8rem;margin:.35rem 0}
.row b{width:1.6rem;font-size:1.1rem}
.bar-wrap{flex:1;background:rgba(128,128,128,.22);border-radius:8px;height:10px;overflow:hidden}
.bar{height:10px;background:linear-gradient(90deg,#6C5CE7,#00B8D9)}
.row span{width:4.5rem;text-align:right;font-variant-numeric:tabular-nums}
.word{font-family:monospace;font-size:2.2rem;letter-spacing:.35rem;min-height:3.4rem;
      padding:.5rem 1rem;border-radius:12px;border:1px dashed rgba(128,128,128,.5)}
.small{opacity:.75;font-size:.9rem}
</style>
""", unsafe_allow_html=True)


# ----------------------------- Modèles -----------------------------
def find_file(name):
    for p in (BASE / name, BASE / "outputs" / name):
        if p.exists():
            return p
    return None


@st.cache_resource(show_spinner="Chargement du modèle…")
def load(model_name, labels_name):
    mp, lp = find_file(model_name), find_file(labels_name)
    if mp is None or lp is None:
        return None, None
    return tf.keras.models.load_model(mp), json.loads(lp.read_text(encoding="utf-8"))


sign_model, sign_labels = load("model_robuste.keras", "labels.json")   # version améliorée si elle existe
if sign_model is None:
    sign_model, sign_labels = load("model.keras", "labels.json")       # sinon l'ancien modèle
write_model, write_labels = load("ecriture.keras", "labels_ecriture.json")
uni_model, uni_labels = load("unifie.keras", "labels_unifie.json")   # modèle unifié (prioritaire s'il existe)


# ----------------------------- Prédictions -----------------------------
def prepare_sign(img):
    """Orientation corrigée, puis image complète complétée en carré avec la couleur du fond (rien n'est coupé)."""
    img = ImageOps.exif_transpose(img).convert("RGB")
    arr = np.asarray(img)
    border = np.concatenate([arr[0], arr[-1], arr[:, 0], arr[:, -1]])
    color = tuple(int(v) for v in np.median(border, axis=0))
    return ImageOps.pad(img, (IMG_SIZE, IMG_SIZE), color=color)


def sign_probs(img):
    x = np.expand_dims(np.asarray(prepare_sign(img), dtype="float32"), 0)  # le modèle normalise lui-même
    if uni_model is not None:                      # modèle unifié : on ne garde que les sorties "signes"
        p = uni_model.predict(x, verbose=0)[0]
        n = len(uni_labels["sign"])
        return p[:n] / p[:n].sum(), uni_labels["sign"]
    return sign_model.predict(x, verbose=0)[0], sign_labels


def write_probs(x28_list):
    if uni_model is not None:                      # modèle unifié : on ne garde que les sorties "écriture"
        X = np.stack([to_model_input(a) for a in x28_list])
        p = uni_model.predict(X, verbose=0)[:, len(uni_labels["sign"]):]
        return p / p.sum(axis=1, keepdims=True), uni_labels["write"]
    return write_model.predict(np.stack(x28_list)[..., None], verbose=0), write_labels


def predict_sign(img):
    probs, labels = sign_probs(img)
    top = np.argsort(probs)[::-1][:3]
    bars = [(labels[i], float(probs[i])) for i in top]
    return {"text": bars[0][0], "conf": bars[0][1], "bars": bars,
            "bars_title": "Les 3 lettres les plus probables", "img": prepare_sign(img)}


def predict_write(img, multi, from_canvas, size_thr, force=None):
    ink = to_ink(img)
    letters = letters_from_ink(ink, multi)
    if not letters:
        return None
    hint = None
    if not multi and len(letters_from_ink(ink, True)) > 1:
        hint = "Votre dessin semble contenir plusieurs lettres : cochez « Plusieurs lettres » pour les lire une par une."
    probs, labels = write_probs([l[0] for l in letters])
    out = [decide_case(p, labels, rel_h if from_canvas else None, size_thr / 100, force=force)
           for p, (_, rel_h) in zip(probs, letters)]
    if len(out) == 1:
        return {"text": out[0][0], "conf": out[0][1], "bars": out[0][2],
                "bars_title": "Les 3 lettres les plus probables", "img": img, "hint": hint}
    return {"text": "".join(o[0] for o in out), "conf": min(o[1] for o in out),
            "bars": [(o[0], o[1]) for o in out], "bars_title": "Confiance pour chaque lettre",
            "img": img, "hint": hint}


# ----------------------------- Entrées -----------------------------
def draw_canvas(width, height, stroke, key):
    kwargs = dict(fill_color="rgba(0,0,0,0)", stroke_width=stroke, stroke_color="#111111",
                  background_color="#FFFFFF", height=height, width=width,
                  drawing_mode="freedraw", update_streamlit=True, key=key)
    try:                                   # versions récentes de la bibliothèque
        canvas = st_canvas(return_image_data=True, **kwargs)
    except TypeError:                      # anciennes versions
        canvas = st_canvas(**kwargs)
    data = getattr(canvas, "image_data", None)
    if data is None:
        return None
    rgba = Image.fromarray(np.asarray(data).astype("uint8")).convert("RGBA")
    bg = Image.new("RGB", rgba.size, "white")
    bg.paste(rgba, mask=rgba.split()[3])
    return bg if np.asarray(bg).std() > 2 else None


# ----------------------------- État et callbacks -----------------------------
for k, v in {"result": None, "word": "", "history": [], "canvas_key": 0}.items():
    st.session_state.setdefault(k, v)


def add_text():
    st.session_state.word += st.session_state.result["text"]


def add_space():
    st.session_state.word += " "


def backspace():
    st.session_state.word = st.session_state.word[:-1]


def clear_word():
    st.session_state.word = ""


def clear_canvas():
    st.session_state.canvas_key += 1


# ----------------------------- Barre latérale -----------------------------
with st.sidebar:
    st.markdown(f"## 🤟 {APP_NAME}")
    mode = st.radio("Mode", [MODE_SIGN, MODE_WRITE], label_visibility="collapsed")
    threshold = st.slider("Seuil de confiance (%)", 30, 95, 60,
                          help="En dessous de ce seuil, le résultat est signalé comme incertain.")
    size_thr, force = 50, None
    if mode == MODE_WRITE:
        casse = st.radio("Majuscule / minuscule (c, o, s, u, v, w, x, y, z...)",
                         ["Selon la taille du tracé", "Toujours majuscule", "Toujours minuscule"],
                         help="Ces lettres ont la même forme en majuscule et en minuscule : le modèle ne peut pas "
                              "les distinguer. Choisissez la casse, ou laissez la taille du tracé décider.")
        force = {"Toujours majuscule": "upper", "Toujours minuscule": "lower"}.get(casse)
        if force is None:
            size_thr = st.slider("Seuil de taille (% de la hauteur du dessin)", 20, 80, 50,
                                 help="Un tracé plus haut que ce seuil est une majuscule, un plus petit est une minuscule.")
    st.markdown("---")
    st.markdown("**Conseils**")
    if mode == MODE_SIGN:
        st.markdown("- Fond uni et clair\n- Bonne lumière, sans ombre\n- Main centrée, bien visible")
    else:
        st.markdown("- Écrivez en lettres d'imprimerie, une lettre à la fois (ou séparées pour un mot)\n"
                    "- Majuscules : grandes. Minuscules : petites\n- Trait moyen, pas trop épais")
    if st.button("Effacer l'historique"):
        st.session_state.history = []

st.markdown(f"""
<div class="hero">
  <div class="hero-title">🤟 {APP_NAME}</div>
  <div class="hero-sub">Reconnaissez une lettre de la langue des signes ou une lettre écrite à la main,
  puis construisez des mots.</div>
</div>
""", unsafe_allow_html=True)

model_ok = uni_model is not None or (sign_model is not None if mode == MODE_SIGN else write_model is not None)
if not model_ok:
    needed = "model.keras et labels.json" if mode == MODE_SIGN else "ecriture.keras et labels_ecriture.json"
    st.error(f"Fichiers introuvables pour ce mode : placez {needed} (ou unifie.keras et labels_unifie.json) "
             "dans le même dossier que app.py, puis relancez l'application.")
    st.stop()

left, right = st.columns([1, 1], gap="large")

# ----------------------------- Colonne gauche -----------------------------
with left:
    st.subheader("1. Fournissez l'image")
    img, source, from_canvas, multi = None, None, False, False

    if mode == MODE_SIGN:
        src = st.radio("Source", ["📁 Importer une image", "📷 Webcam"], horizontal=True,
                       label_visibility="collapsed")
        if src.startswith("📁"):
            f = st.file_uploader("Image du signe", type=["jpg", "jpeg", "png"], label_visibility="collapsed")
            if f is not None:
                img, source = Image.open(f), "Import"
                st.image(img, width=340)
        else:
            f = st.camera_input("Photo de votre main", label_visibility="collapsed")
            if f is not None:
                img, source = Image.open(f), "Webcam"
    else:
        src = st.radio("Source", ["✏️ Dessiner", "📁 Importer une image"], horizontal=True,
                       label_visibility="collapsed")
        multi = st.checkbox("Plusieurs lettres (écrire un mot) : décochez pour une seule lettre", value=True)
        if src.startswith("✏️"):
            if not CANVAS_OK:
                st.info("Module de dessin absent : `pip install \"streamlit-drawable-canvas[image]\"`")
            else:
                stroke = st.slider("Épaisseur du trait", 4, 30, 12)
                w, h = (560, 240) if multi else (340, 340)
                img = draw_canvas(w, h, stroke, f"canvas_{st.session_state.canvas_key}_{multi}")
                source, from_canvas = "Dessin", True
                st.button("Effacer le dessin", on_click=clear_canvas)
        else:
            f = st.file_uploader("Photo d'une lettre écrite (encre foncée sur fond clair)",
                                 type=["jpg", "jpeg", "png"], label_visibility="collapsed")
            if f is not None:
                img, source = Image.open(f), "Import"
                st.image(img, width=340)

    st.subheader("2. Lancez l'analyse")
    if st.button("🔍 Lancer la prédiction", type="primary"):
        if img is None:
            st.warning("Ajoutez d'abord une image ou un dessin.")
        else:
            with st.spinner("Analyse en cours…"):
                res = predict_sign(img) if mode == MODE_SIGN else predict_write(img, multi, from_canvas, size_thr, force)
            if res is None:
                st.warning("Aucun tracé détecté dans l'image.")
            else:
                res["source"] = source
                st.session_state.result = res
                st.session_state.history.insert(0, {
                    "Heure": datetime.now().strftime("%H:%M:%S"), "Mode": "Signes" if mode == MODE_SIGN else "Écriture",
                    "Source": source, "Résultat": res["text"], "Confiance (%)": round(res["conf"] * 100, 1)})

# ----------------------------- Colonne droite -----------------------------
with right:
    st.subheader("3. Résultat")
    res = st.session_state.result
    if res is None:
        st.markdown('<div class="card small">Le résultat apparaîtra ici après la prédiction.</div>',
                    unsafe_allow_html=True)
    else:
        c1, c2 = st.columns([1, 1])
        with c1:
            st.image(res["img"], caption=f"Image analysée ({res['source']})", width=200)
        with c2:
            size = "5.5rem" if len(res["text"]) == 1 else "2.8rem"
            st.markdown(f'<div class="letter" style="font-size:{size}">{res["text"]}</div>'
                        f'<div class="conf">{res["conf"] * 100:.1f} % de confiance</div>', unsafe_allow_html=True)
        if res["conf"] * 100 < threshold:
            st.warning("Résultat incertain : essayez avec une image plus nette (fond uni, bon contraste).")
        else:
            st.success("Résultat fiable.")
        if res.get("hint"):
            st.info(res["hint"])
        st.markdown(f"**{res['bars_title']}**")
        st.markdown("".join(
            f'<div class="row"><b>{l}</b><div class="bar-wrap"><div class="bar" '
            f'style="width:{p * 100:.0f}%"></div></div><span>{p * 100:.1f} %</span></div>'
            for l, p in res["bars"]), unsafe_allow_html=True)

    st.markdown("#### ✍️ Construire un texte")
    word = st.session_state.word
    st.markdown(f'<div class="word">{word if word else "&nbsp;"}</div>', unsafe_allow_html=True)
    b1, b2, b3, b4 = st.columns(4)
    b1.button("➕ Ajouter", on_click=add_text, disabled=res is None)
    b2.button("␣ Espace", on_click=add_space)
    b3.button("⌫ Retour", on_click=backspace)
    b4.button("🗑 Effacer", on_click=clear_word)

st.markdown("---")
if st.session_state.history:
    st.subheader("Historique des prédictions")
    st.dataframe(pd.DataFrame(st.session_state.history[:10]), hide_index=True)

with st.expander("À propos de ce projet"):
    st.markdown(f"""
**{APP_NAME}** réunit deux modèles de Deep Learning.

- **Langue des signes** : MobileNetV2 pré-entraîné (transfert d'apprentissage), adapté à des photos de mains
  qui signent les lettres de l'alphabet.
- **Écriture manuscrite** : un réseau convolutif entraîné sur EMNIST (lettres majuscules et minuscules
  écrites à la main). Les images sont recadrées, centrées et réduites en 28×28 comme dans la base.

**Limites** : l'écriture en lettres d'imprimerie fonctionne, pas l'écriture cursive. Les accents (é, è, à, ç…)
ne sont pas reconnus. Pour les lettres dont la majuscule et la minuscule ont la même forme (c, o, s, u, v, w,
x, z…), la casse est déduite de la taille du tracé.
""")
