"""
SignWrite - Lecture de la langue des signes (photo de main) et de l'écriture manuscrite (dessin).

Fichiers requis dans le même dossier :
    app.py, ecriture.py, mots.py (+ mots.txt, facultatif : suggestions de mots)
    model_robuste.keras ou model.keras + labels.json   (modèle langue des signes)
    ecriture.keras + labels_ecriture.json        (modèle écriture manuscrite)
Lancement : streamlit run app.py
"""
import json
import pathlib
import textwrap
from datetime import datetime

import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps

from ecriture import AMBIGUOUS, add_accent, decide_case, letters_from_ink, to_ink, to_model_input
from mots import load_words, suggest

try:  # le dessin est optionnel
    from streamlit_drawable_canvas import st_canvas
    CANVAS_OK = True
except Exception:
    CANVAS_OK = False

try:  # la vidéo est optionnelle (pip install streamlit-webrtc av)
    import av
    from streamlit_webrtc import WebRtcMode, webrtc_streamer
    WEBRTC_OK = True
except Exception:
    WEBRTC_OK = False


class FrameKeeper:
    """Garde la dernière image du flux vidéo (une instance par visiteur)."""
    def __init__(self):
        self.last = None

    def recv(self, frame):
        self.last = frame.to_ndarray(format="rgb24")
        return frame


APP_NAME = "SignWrite"
IMG_SIZE = 224
BASE = pathlib.Path(__file__).parent
MODE_SIGN, MODE_WRITE = "🤟 Langue des signes (photo)", "✏️ Écriture manuscrite (dessin)"
AMBIG_TXT = ", ".join(sorted(AMBIGUOUS))   # liste affichée = liste réellement utilisée par le code

LOGO_PATH = BASE / "logo.png"
LOGO_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 130 130" width="{s}" height="{s}">'
    '<defs><linearGradient id="sw-g" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#7C9CFF"/>'
    '<stop offset="1" stop-color="#F08BC4"/></linearGradient></defs>'
    '<rect x="1" y="1" width="128" height="128" rx="30" fill="#131928" stroke="#2A3350" stroke-width="1.5"/>'
    '<g fill="url(#sw-g)"><rect x="30" y="34" width="14" height="44" rx="7"/><rect x="46" y="26" width="14" height="52" rx="7"/>'
    '<rect x="62" y="30" width="14" height="48" rx="7"/><rect x="78" y="40" width="14" height="38" rx="7"/>'
    '<rect x="30" y="62" width="62" height="36" rx="16"/>'
    '<rect x="16" y="62" width="14" height="30" rx="7" transform="rotate(-25 23 77)"/></g>'
    '<path d="M26 112Q48 102 64 112T104 110" fill="none" stroke="#F08BC4" stroke-width="5" stroke-linecap="round"/></svg>')

st.set_page_config(page_title=f"{APP_NAME}", page_icon=str(LOGO_PATH) if LOGO_PATH.exists() else "✋", layout="wide",
                   initial_sidebar_state="collapsed")

# Design sombre : les couleurs sont fixées ici (aucune détection du thème du navigateur), donc le texte est
# toujours lisible. Le fichier .streamlit/config.toml (base = "dark") habille en plus les widgets Streamlit.
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:ital,opsz,wght@0,9..144,500;0,9..144,600;1,9..144,500&family=Inter:wght@400;500;600;700&display=swap');
:root{
  color-scheme:dark;
  --bg:#0A0D14; --bg2:#0E121B; --surface:#121723; --surface2:#171D2C;
  --line:rgba(255,255,255,.08); --line2:rgba(255,255,255,.16);
  --text:#E9EDF6; --muted:#9AA6BD; --faint:#6B778F;
  --a1:#7C9CFF; --a2:#B58CFF; --a3:#F08BC4;
  --grad:linear-gradient(120deg,#7C9CFF 0%,#B58CFF 55%,#F08BC4 100%);
  --serif:'Fraunces',Georgia,'Times New Roman',serif;
  --sans:'Inter',system-ui,-apple-system,'Segoe UI',Roboto,sans-serif;
}
html,body{color-scheme:dark}
.stApp{
  background:
    radial-gradient(1100px 520px at 10% -8%,rgba(124,156,255,.14),transparent 60%),
    radial-gradient(900px 480px at 96% 0%,rgba(240,139,196,.10),transparent 55%),
    var(--bg) !important;
  background-attachment:fixed !important;
  color:var(--text);font-family:var(--sans)}
[data-testid="stAppViewContainer"],[data-testid="stHeader"],[data-testid="stMain"]{background:transparent !important}
.stAppDeployButton{display:none}
.block-container{padding-top:3.4rem;max-width:1180px}

/* ---- Texte ---- */
.stApp p,.stApp li,.stApp label,.stApp span,[data-testid="stMarkdownContainer"]{color:var(--text)}
[data-testid="stCaptionContainer"],[data-testid="stCaptionContainer"] *{color:var(--muted) !important}
h1,h2,h3,h4,h5{color:var(--text) !important;letter-spacing:-.01em}
[data-testid="stHeading"] h2,[data-testid="stHeading"] h3{font-family:var(--serif);font-weight:600;letter-spacing:-.015em}
a{color:var(--a1)}
hr{border-color:var(--line) !important}
::-webkit-scrollbar{width:10px;height:10px}
::-webkit-scrollbar-thumb{background:rgba(255,255,255,.14);border-radius:8px}
::-webkit-scrollbar-track{background:transparent}

/* ---- Barre du haut ---- */
.st-key-topbar{border-bottom:1px solid var(--line);margin-bottom:1.8rem;padding-bottom:.7rem}
.st-key-topbar [data-testid="stHorizontalBlock"]{align-items:center}
.brand{font-family:var(--serif);font-size:1.55rem;font-weight:600;color:var(--text);letter-spacing:-.01em}
.brand span{font-style:italic;background:var(--grad);-webkit-background-clip:text;background-clip:text;-webkit-text-fill-color:transparent}
.st-key-topbar button[role="radio"],.st-key-topbar [data-testid^="stBaseButton-segmented"]{
  background:transparent !important;border:1px solid transparent !important;border-radius:999px !important;
  color:var(--muted) !important;font-weight:500;padding:.35rem 1rem}
.st-key-topbar button[role="radio"] p,.st-key-topbar [data-testid^="stBaseButton-segmented"] p{color:inherit !important}
.st-key-topbar button[role="radio"]:hover,.st-key-topbar [data-testid^="stBaseButton-segmented"]:hover{color:var(--text) !important;background:rgba(255,255,255,.05) !important}
.st-key-topbar button[aria-checked="true"],.st-key-topbar [data-testid="stBaseButton-segmented_controlActive"]{
  background:rgba(124,156,255,.14) !important;border-color:rgba(124,156,255,.45) !important;color:#fff !important}
.st-key-topbar [data-testid="stColumn"]:last-child{align-items:flex-end}
.st-key-topbar [data-testid="stButtonGroup"],.st-key-topbar [data-baseweb="button-group"]{background:transparent !important;border:0 !important;gap:.25rem;justify-content:flex-end}

/* ---- Accueil ---- */
.hero{position:relative;overflow:hidden;display:flex;align-items:center;justify-content:space-between;gap:2rem;
  padding:3rem 3rem;margin-bottom:1.6rem;border-radius:26px;border:1px solid var(--line2);
  background:
    radial-gradient(620px 280px at 100% 0%,rgba(240,139,196,.17),transparent 60%),
    radial-gradient(720px 340px at 0% 100%,rgba(124,156,255,.18),transparent 60%),
    linear-gradient(180deg,#151B2A,#0F1420);
  box-shadow:0 28px 70px rgba(0,0,0,.5),inset 0 1px 0 rgba(255,255,255,.06)}
.eyebrow{display:inline-block;font-size:.74rem;font-weight:600;letter-spacing:.16em;text-transform:uppercase;
  color:var(--a1);border:1px solid rgba(124,156,255,.32);background:rgba(124,156,255,.08);
  padding:.32rem .8rem;border-radius:999px;margin-bottom:1.1rem}
.hero-title{font-family:var(--serif);font-size:3.9rem;font-weight:600;line-height:1.04;letter-spacing:-.025em;color:#fff}
.hero-title em{font-style:italic;background:var(--grad);-webkit-background-clip:text;background-clip:text;
  -webkit-text-fill-color:transparent;padding-right:.06em}
.hero-sub{color:var(--muted);font-size:1.14rem;margin-top:1rem;max-width:34rem;line-height:1.6}
.hero-logo{flex:0 0 auto;filter:drop-shadow(0 12px 30px rgba(124,156,255,.28))}
@media (max-width:760px){.hero{flex-direction:column-reverse;align-items:flex-start;padding:2rem 1.5rem}.hero-title{font-size:2.7rem}}

.page-head{padding:.1rem 0 .2rem 0;margin-bottom:1.2rem}
.page-head .t{font-family:var(--serif);font-size:2.1rem;font-weight:600;color:var(--text);letter-spacing:-.02em}
.page-head .t::after{content:"";display:block;width:3.2rem;height:3px;border-radius:3px;background:var(--grad);margin-top:.5rem}
.page-head .s{color:var(--muted);margin-top:.5rem}

.card,.feat,.stat{background:linear-gradient(180deg,var(--surface2),var(--surface));border:1px solid var(--line);
  border-radius:18px;box-shadow:inset 0 1px 0 rgba(255,255,255,.04),0 14px 34px rgba(0,0,0,.35)}
.card{padding:1.2rem 1.4rem}
.feat{position:relative;overflow:hidden;padding:1.5rem 1.5rem 1.4rem;height:100%;min-height:12.5rem;transition:transform .2s ease,border-color .2s ease}
.feat:hover{transform:translateY(-3px);border-color:var(--line2)}
.feat::before{content:"";position:absolute;left:0;right:0;top:0;height:2px;background:var(--grad)}
.feat .ico{width:2.6rem;height:2.6rem;border-radius:13px;display:flex;align-items:center;justify-content:center;
  font-size:1.25rem;margin-bottom:.9rem;background:rgba(124,156,255,.12);border:1px solid rgba(124,156,255,.28)}
.feat.pink .ico{background:rgba(240,139,196,.12);border-color:rgba(240,139,196,.3)}
.feat h4{margin:.1rem 0 .5rem 0;font-size:1.12rem;font-weight:600;color:var(--text) !important}
.feat p{color:var(--muted) !important;margin:0;font-size:.96rem;line-height:1.6}
.stat{padding:1rem 1rem;text-align:center}
.stat b{display:block;font-family:var(--serif);font-size:2.2rem;font-weight:600;line-height:1.15;
  background:var(--grad);-webkit-background-clip:text;background-clip:text;-webkit-text-fill-color:transparent}
.stat span{color:var(--muted) !important;font-size:.88rem}

.step{display:flex;gap:1rem;align-items:flex-start;margin:.85rem 0}
.step i{flex:0 0 2.2rem;height:2.2rem;border-radius:50%;background:var(--grad);color:#0A0D14;font-style:normal;
  font-weight:700;display:flex;align-items:center;justify-content:center;box-shadow:0 6px 18px rgba(124,156,255,.28)}
.step div{color:var(--muted) !important;line-height:1.6;padding-top:.1rem}
.step div b{color:var(--text) !important;font-weight:600}
.note{border:1px solid rgba(240,139,196,.24);border-left:3px solid var(--a3);background:rgba(240,139,196,.07);
  border-radius:12px;padding:.85rem 1.1rem;color:#F1D4E5 !important}
.note b{color:#fff !important}

/* ---- Résultat ---- */
.letter{font-family:var(--serif);font-weight:600;line-height:1.05;background:var(--grad);
  -webkit-background-clip:text;background-clip:text;-webkit-text-fill-color:transparent}
.conf{font-size:1.05rem;font-weight:500;color:var(--muted) !important;margin-top:.3rem}
.row{display:flex;align-items:center;gap:.8rem;margin:.45rem 0}
.row b{width:1.6rem;font-size:1.1rem;color:var(--text) !important}
.bar-wrap{flex:1;background:rgba(255,255,255,.07);border-radius:8px;height:8px;overflow:hidden}
.bar{height:8px;border-radius:8px;background:var(--grad)}
.row span{width:4.5rem;text-align:right;font-variant-numeric:tabular-nums;color:var(--muted) !important;font-size:.92rem}
.word{font-family:'JetBrains Mono',ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;font-size:2rem;letter-spacing:.3rem;
  min-height:3.5rem;color:var(--text) !important;padding:.55rem 1.1rem;border-radius:14px;
  border:1px dashed var(--line2);background:var(--bg2);word-break:break-word}
.small{color:var(--muted) !important;font-size:.92rem}
.footer{color:var(--faint) !important;font-size:.84rem;text-align:center;padding:1.6rem 0 .4rem 0}

/* ---- Boutons ---- */
div.stButton>button,div.stDownloadButton>button,[data-testid="stFileUploaderDropzone"] button{
  border-radius:12px;border:1px solid var(--line2);background:var(--surface2);color:var(--text);
  font-weight:500;transition:all .15s ease}
div.stButton>button:hover,div.stDownloadButton>button:hover{border-color:var(--a1);background:#1D2536;color:#fff}
div.stButton>button p,div.stDownloadButton>button p{color:inherit !important}
div.stButton>button[kind="primary"],button[data-testid="stBaseButton-primary"]{
  background:var(--grad) !important;border:0 !important;color:#0A0D14 !important;font-weight:600;
  box-shadow:0 8px 24px rgba(124,156,255,.28)}
div.stButton>button[kind="primary"]:hover,button[data-testid="stBaseButton-primary"]:hover{filter:brightness(1.08);transform:translateY(-1px)}
div.stButton>button[kind="primary"] p,button[data-testid="stBaseButton-primary"] p{color:#0A0D14 !important}
div.stButton>button:disabled,div.stDownloadButton>button:disabled{opacity:.4}

/* ---- Widgets Streamlit ---- */
[data-testid="stExpander"] details{background:var(--surface) !important;border:1px solid var(--line) !important;border-radius:14px !important}
[data-testid="stExpander"] summary:hover{color:#fff}
[data-testid="stFileUploaderDropzone"]{background:var(--surface) !important;border:1px dashed var(--line2) !important;border-radius:14px}
[data-testid="stFileUploaderDropzone"] *{color:var(--muted)}
[data-testid="stFileUploaderDropzone"] button{color:var(--text)}
button[role="tab"]{color:var(--muted) !important}
button[role="tab"][aria-selected="true"]{color:var(--text) !important}
[data-testid="stDataFrame"]{border:1px solid var(--line);border-radius:14px;overflow:hidden}
[data-testid="stAlert"]{border-radius:12px}
[data-testid="stCameraInput"]{border-radius:14px;overflow:hidden}
iframe[title*="canvas"]{border-radius:14px;border:1px solid var(--line2);box-shadow:0 14px 34px rgba(0,0,0,.4);background:#fff}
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
    """Renvoie (modèle, étiquettes, erreur). Un fichier absent n'est pas une erreur ; un fichier illisible en est une."""
    mp, lp = find_file(model_name), find_file(labels_name)
    if mp is None or lp is None:
        return None, None, None
    try:
        return tf.keras.models.load_model(mp), json.loads(lp.read_text(encoding="utf-8")), None
    except Exception as e:  # version de Keras incompatible, fichier corrompu...
        return None, None, f"{mp.name} : {type(e).__name__} : {e}"


@st.cache_data
def get_words():
    return load_words(BASE / "mots.txt")


LOAD_ERRORS = []
sign_model, sign_labels, err = load("model_robuste.keras", "labels.json")   # version améliorée si elle existe
SIGN_MODEL_NAME = "model_robuste.keras"
if err:
    LOAD_ERRORS.append(err)
if sign_model is None:
    sign_model, sign_labels, err = load("model.keras", "labels.json")       # sinon l'ancien modèle
    SIGN_MODEL_NAME = "model.keras"
    if err:
        LOAD_ERRORS.append(err)
write_model, write_labels, err = load("ecriture.keras", "labels_ecriture.json")
if err:
    LOAD_ERRORS.append(err)
uni_model, uni_labels, err = load("unifie.keras", "labels_unifie.json")   # modèle unifié (prioritaire s'il existe)
if err:
    LOAD_ERRORS.append(err)
WORDS = get_words()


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
    hint = None
    if bars[0][0] in ("J", "Z"):
        hint = ("J et Z sont des gestes en mouvement : une photo fixe ne les représente pas fidèlement, "
                "le résultat peut être peu fiable.")
    return {"text": bars[0][0], "conf": bars[0][1], "bars": bars, "hint": hint,
            "bars_title": "Les 3 lettres les plus probables", "img": prepare_sign(img)}


def predict_write(img, multi, from_canvas, size_thr, force=None, spaces=False, space_ratio=0.7):
    ink = to_ink(img)
    letters = letters_from_ink(ink, multi, space_ratio)
    if not letters:
        return None
    hint = None
    if not multi and len(letters_from_ink(ink, True, space_ratio)) > 1:
        hint = "Votre dessin semble contenir plusieurs lettres : cochez « Plusieurs lettres » pour les lire une par une."
    probs, labels = write_probs([l[0] for l in letters])
    out = []
    for p, (_, rel_h, _sp, accent) in zip(probs, letters):
        ch, conf, top = decide_case(p, labels, rel_h if from_canvas else None, size_thr / 100, force=force)
        ch = add_accent(ch, accent)            # é, è, à, ù, â, ê, î, ô, û, ë, ï, ü, ç si un accent a été dessiné
        out.append((ch, conf, [(ch, top[0][1])] + top[1:]))
    if len(out) == 1:
        return {"text": out[0][0], "conf": out[0][1], "bars": out[0][2],
                "bars_title": "Les 3 lettres les plus probables", "img": img, "hint": hint}
    text = ""
    for o, (_, _, space_before, _acc) in zip(out, letters):
        text += (" " if spaces and space_before else "") + o[0]
    return {"text": text, "conf": min(o[1] for o in out),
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
for k, v in {"result": None, "word": "", "history": [], "canvas_key": 0, "snap": None}.items():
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


def apply_suggestion(word):
    """Remplace le mot en cours (après le dernier espace) par le mot suggéré."""
    head, sep, _ = st.session_state.word.rpartition(" ")
    st.session_state.word = head + sep + word


# ----------------------------- Pages -----------------------------
PAGE_HOME, PAGE_TEST, PAGE_ABOUT = "Accueil", "Tester l'application", "À propos"
st.session_state.setdefault("page", PAGE_HOME)


def md(text):
    st.markdown(textwrap.dedent(text))


def go_test():
    st.session_state.page = PAGE_TEST
    st.session_state._last_page = PAGE_TEST


def keep_page():
    """Empêche de désélectionner la page courante dans la barre du haut."""
    if st.session_state.page is None:
        st.session_state.page = st.session_state._last_page
    st.session_state._last_page = st.session_state.page


def render_home():
    st.markdown('<div class="hero"><div><div class="eyebrow">Projet de Deep Learning</div>'
                '<div class="hero-title">Sign<em>Write</em></div>'
                '<div class="hero-sub">De la langue des signes et de l\'écriture manuscrite au texte : '
                'reconnaissez une lettre, puis composez vos mots.</div></div>'
                '<div class="hero-logo">' + LOGO_SVG.format(s=120) + '</div></div>', unsafe_allow_html=True)
    st.markdown(
        f"**{APP_NAME}** est une application web qui reconnaît **une lettre de la langue des signes (A-Z)** "
        "à partir d'une photo de main, ainsi que **des lettres écrites à la main** (majuscules, minuscules et "
        "accents français), dessinées sur un canevas ou importées en image. Vous composez ensuite des mots et des "
        "phrases lettre par lettre, avec des suggestions de mots et l'export du texte.")
    st.markdown('<div class="note"><b>À savoir :</b> l\'application reconnaît des <b>lettres</b>, pas des mots entiers. '
                'Les mots sont construits lettre par lettre.</div>', unsafe_allow_html=True)
    st.write("")
    k1, k2, k3, k4 = st.columns(4)
    for col, big, small in ((k1, "26", "lettres de la langue des signes"), (k2, "52", "classes d'écriture (A-Z, a-z)"),
                            (k3, "13", "accents français détectés"), (k4, "2", "modèles de Deep Learning")):
        col.markdown(f'<div class="stat"><b>{big}</b><span>{small}</span></div>', unsafe_allow_html=True)
    st.write("")
    st.subheader("Ce que vous pouvez faire")
    c1, c2, c3 = st.columns(3, gap="medium")
    c1.markdown('<div class="feat"><div class="ico">🤟</div><h4>Langue des signes</h4><p>Importez une photo ou utilisez la webcam. '
                'Le résultat affiche la lettre, la confiance et les 3 lettres les plus probables.</p></div>',
                unsafe_allow_html=True)
    c2.markdown('<div class="feat pink"><div class="ico">✍️</div><h4>Écriture manuscrite</h4><p>Dessinez sur le canevas ou importez une image : '
                'une lettre, un mot ou une phrase, avec détection des espaces et des accents.</p></div>',
                unsafe_allow_html=True)
    c3.markdown('<div class="feat"><div class="ico">🧩</div><h4>Composition de texte</h4><p>Ajoutez les lettres au texte, profitez des '
                'suggestions de mots, puis téléchargez le résultat en fichier .txt.</p></div>', unsafe_allow_html=True)
    st.write("")
    st.subheader("Comment ça marche")
    st.markdown("""
<div class="step"><i>1</i><div><b>Fournissez une image.</b> Photo d'une main, webcam, dessin ou image importée.</div></div>
<div class="step"><i>2</i><div><b>Lancez l'analyse.</b> Le modèle propose une lettre et indique son niveau de confiance ;
le résultat est signalé « fiable » ou « incertain » selon le seuil que vous réglez.</div></div>
<div class="step"><i>3</i><div><b>Composez votre texte.</b> Ajoutez la lettre, utilisez les suggestions, effacez ou téléchargez.</div></div>
""", unsafe_allow_html=True)
    st.write("")
    st.button("Commencer le test", type="primary", on_click=go_test)


def render_about():
    st.markdown('<div class="page-head"><div class="t">À propos de SignWrite</div>'
                '<div class="s">L\'application, les modèles utilisés et la façon de lire la confiance.</div></div>',
                unsafe_allow_html=True)
    t1, t2, t3, t4 = st.tabs(["L'application", "Les modèles", "La confiance", "Limites"])
    with t1:
        md("""
        ### Objectif
        La communication entre personnes sourdes et entendantes, et l'apprentissage de l'alphabet dactylologique,
        restent difficiles sans interprète. **SignWrite** est un outil accessible en ligne, sans installation, qui
        transforme un geste ou une écriture en texte.

        ### Fonctionnalités
        - **Langue des signes** : import d'image ou photo webcam, résultat avec confiance et top 3 des lettres.
        - **Écriture manuscrite** : dessin ou import d'image, une lettre ou plusieurs (mot, phrase avec espaces).
        - **Accents français** : é, è, ê, ë, à, â, ù, û, ü, î, ï, ô, ç.
        - **Casse** : automatique, tout en majuscules ou tout en minuscules.
        - **Construction de texte** : ajout, espace, retour arrière, effacement, suggestions de mots,
          téléchargement en .txt et historique des prédictions.

        ### Technologies
        Python, TensorFlow / Keras, Streamlit, Pillow, NumPy et pandas.
        """)
    with t2:
        md("""
        Chaque mode a **son propre modèle** et son propre prétraitement, car les données et les formats d'entrée
        sont très différents.

        ### Modèle de la langue des signes
        - **Type** : transfert d'apprentissage avec **MobileNetV2**, entrée 224×224×3, **26 classes** (A-Z).
        - **Tête de classification** : GlobalAveragePooling, Dropout 0,3, Dense 26 (softmax).
        - **Préparation de l'image** : orientation corrigée, image complétée en carré avec la couleur du fond
          (rien n'est coupé), puis redimensionnée en 224×224.
        - **Pourquoi MobileNetV2** : léger et rapide, adapté à un hébergement gratuit, et le transfert
          d'apprentissage donne de bons résultats avec peu de données.

        ### Modèle d'écriture manuscrite
        - **Type** : réseau convolutif (CNN) entraîné de zéro sur **EMNIST ByClass**, entrée 28×28×1, **52 classes**
          (A-Z puis a-z).
        - **Architecture** : deux blocs Conv + BatchNorm + MaxPool + Dropout (32 puis 64 filtres), Dense 256,
          Dropout 0,4, Dense 52.
        - **Prétraitement** : trait blanc sur fond noir comme EMNIST, segmentation des lettres de gauche à droite,
          détection des espaces, mise au format 28×28.
        - **Accents** : détectés par des règles géométriques (position et forme des petits tracés), car le réseau
          ne connaît que 52 classes.
        - **Casse** : pour les lettres de même forme en majuscule et minuscule (%s), la casse est déduite de la
          taille du tracé, car EMNIST normalise la taille des lettres.
        """ % AMBIG_TXT)
    with t3:
        md("""
        ### Ce que mesure la confiance
        Le pourcentage affiché est la **probabilité que le modèle attribue à la lettre proposée** (sortie softmax).
        Il indique à quel point le modèle « hésite » entre les lettres. **Ce n'est pas une garantie** que la lettre
        soit correcte : un modèle peut se tromper avec une confiance élevée, notamment sur des images très
        différentes de celles de son entraînement (fond chargé, faible lumière, main décentrée).

        ### Seuil « fiable » / « incertain »
        Le seuil est réglable dans le menu de la page de test (60 % par défaut).
        """)
        st.dataframe(pd.DataFrame({
            "Confiance": ["≥ seuil", "< seuil"],
            "Message": ["Résultat fiable", "Résultat incertain"],
            "Conseil": ["Vérifier tout de même visuellement", "Reprendre une image plus nette (fond uni, bon contraste)"]}),
            hide_index=True, width="stretch")
        md("""
        ### Pour un mot ou une phrase
        La confiance affichée est celle de la **lettre la moins sûre** ; le détail lettre par lettre est donné
        dans le graphique des résultats.

        ### Comment la fiabilité est évaluée
        - **Écriture** : jeu de test officiel d'EMNIST, accuracy avec casse (A différent de a) et sans tenir compte
          de la casse, matrice de confusion.
        - **Signes** : photos personnelles hors base d'entraînement, présence de la bonne lettre dans le top 3,
          confusions entre lettres proches.
        - **Confiance** : accuracy par tranche de confiance et choix du seuil.
        """)
    with t4:
        md("""
        - Reconnaissance de **lettres** uniquement, pas de mots entiers.
        - Écriture en **lettres d'imprimerie** uniquement (pas de cursive).
        - Un accent qui **touche** la lettre ne peut pas être séparé.
        - La casse des lettres ambiguës dépend de la **taille du tracé**.
        - Signes : fond uni, bonne lumière et main centrée recommandés. **J** et **Z** sont des gestes en
          mouvement : une photo fixe ne les représente pas fidèlement.
        - La webcam prend une **photo** : ce n'est pas de la reconnaissance en temps réel.
        - Les suggestions viennent d'une petite liste de mots et ne remplacent pas un correcteur orthographique.
        - Hébergement gratuit : mise en veille après inactivité et ressources limitées.
        """)
    st.write("")
    st.button("Essayer l'application", type="primary", on_click=go_test)


# ----------------------------- Navigation (en haut) -----------------------------
st.session_state.setdefault("_last_page", st.session_state.page)
with st.container(key="topbar"):
    head_brand, head_nav = st.columns([1, 2], vertical_alignment="bottom")
    with head_brand:
        st.markdown('<div class="brand-box" style="display:flex;align-items:center;gap:.6rem">' + LOGO_SVG.format(s=44) +
                    '<div class="brand">Sign<span>Write</span></div></div>', unsafe_allow_html=True)
    with head_nav:
        st.segmented_control("Navigation", [PAGE_HOME, PAGE_TEST, PAGE_ABOUT], key="page",
                             label_visibility="collapsed", on_change=keep_page)
page = st.session_state.page
if page == PAGE_HOME:
    render_home()
    st.markdown(f'<div class="footer">{APP_NAME} · Projet de Deep Learning · TensorFlow / Keras · Streamlit</div>',
                unsafe_allow_html=True)
    st.stop()
if page == PAGE_ABOUT:
    render_about()
    st.markdown(f'<div class="footer">{APP_NAME} · Projet de Deep Learning · TensorFlow / Keras · Streamlit</div>',
                unsafe_allow_html=True)
    st.stop()

# ----------------------------- Page de test : réglages -----------------------------
st.markdown('<div class="page-head"><div class="t">Tester l\'application</div>'
            '<div class="s">Fournissez une image, lancez l\'analyse, puis composez votre texte.</div></div>',
            unsafe_allow_html=True)
mode = st.radio("Mode", [MODE_SIGN, MODE_WRITE], horizontal=True, label_visibility="collapsed")
with st.expander("⚙️ Réglages et conseils"):
    threshold = st.slider("Seuil de confiance (%)", 30, 95, 60,
                          help="En dessous de ce seuil, le résultat est signalé comme incertain.")
    size_thr, force, space_ratio = 50, None, 0.7
    if mode == MODE_WRITE:
        casse = st.radio("Majuscule / minuscule",
                         ["Automatique", "Tout en majuscules", "Tout en minuscules"],
                         help="Automatique : le modèle choisit la casse ; pour les lettres de même forme dans les deux "
                              f"casses ({AMBIG_TXT}), c'est la taille du tracé qui décide. "
                              "Tout en majuscules / minuscules : la lettre reconnue est convertie dans la casse choisie, "
                              "même si vous avez dessiné l'autre.")
        force = {"Tout en majuscules": "upper", "Tout en minuscules": "lower"}.get(casse)
        if force is None:
            size_thr = st.slider("Seuil de taille (% de la hauteur du dessin)", 20, 80, 50,
                                 help="Un tracé plus haut que ce seuil est une majuscule, un plus petit est une minuscule.")
        space_ratio = st.slider("Écart pour séparer deux mots", 0.4, 1.5, 0.7, 0.05,
                                help="Un espace est ajouté si l'écart entre deux lettres dépasse cette fraction de la "
                                     "hauteur des lettres. Augmentez si des espaces apparaissent à tort, diminuez s'ils manquent.")
    st.markdown("---")
    st.markdown("**Conseils**")
    if mode == MODE_SIGN:
        st.markdown("- Fond uni et clair\n- Bonne lumière, sans ombre\n- Main centrée, bien visible")
    else:
        st.markdown("- Écrivez en lettres d'imprimerie, une lettre à la fois (ou séparées pour un mot)\n"
                    "- Majuscules : grandes. Minuscules : petites\n- Trait moyen, pas trop épais\n"
                    "- Accents : dessinez-les au-dessus de la lettre, **sans toucher** la lettre "
                    "(é è ê ë à â ù û ü î ï ô ; cédille ç en dessous)")
    if st.button("Effacer l'historique"):
        st.session_state.history = []
    if mode == MODE_SIGN and sign_model is not None:
        st.caption(f"Modèle des signes utilisé : {SIGN_MODEL_NAME}")


model_ok = uni_model is not None or (sign_model is not None if mode == MODE_SIGN else write_model is not None)
if not model_ok:
    needed = ("model_robuste.keras (ou model.keras) et labels.json" if mode == MODE_SIGN
              else "ecriture.keras et labels_ecriture.json")
    st.error(f"Modèle indisponible pour ce mode : placez {needed} (ou unifie.keras et labels_unifie.json) "
             "dans le même dossier que app.py, puis relancez l'application.")
    for e in LOAD_ERRORS:
        st.warning(f"Erreur de chargement - {e}\n\nVérifiez que la version de Keras/TensorFlow correspond à "
                   "celle de requirements.txt (modèles sauvegardés avec Keras 3.13.2).")
    st.stop()

left, right = st.columns([1, 1], gap="large")

# ----------------------------- Colonne gauche -----------------------------
with left:
    st.subheader("1. Fournissez l'image")
    img, source, from_canvas, multi, spaces = None, None, False, False, False

    if mode == MODE_SIGN:
        sources = ["📁 Importer une image", "📷 Webcam (photo)"] + (["🎥 Webcam (vidéo)"] if WEBRTC_OK else [])
        src = st.radio("Source", sources, horizontal=True, label_visibility="collapsed")
        if src.startswith("📁"):
            f = st.file_uploader("Image du signe", type=["jpg", "jpeg", "png"], label_visibility="collapsed")
            if f is not None:
                img, source = Image.open(f), "Import"
                st.image(img, width=340)
        elif src.startswith("📷"):
            st.caption("Si la caméra ne s'affiche pas : autorisez-la dans le navigateur (cadenas à gauche de l'adresse), "
                       "fermez Teams/Zoom, puis rechargez la page. Sinon, utilisez « Importer une image ».")
            f = st.camera_input("Photo de votre main", key="cam_signes", label_visibility="collapsed")
            if f is not None:
                img, source = Image.open(f), "Webcam"
        else:
            ctx = webrtc_streamer(
                key="video_signes", mode=WebRtcMode.SENDRECV, video_processor_factory=FrameKeeper,
                media_stream_constraints={"video": True, "audio": False},
                rtc_configuration={"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]})
            if st.button("📸 Capturer l'image"):
                last = ctx.video_processor.last if ctx.video_processor else None
                if last is None:
                    st.warning("Démarrez la vidéo (bouton START) puis réessayez.")
                else:
                    st.session_state.snap = Image.fromarray(last)
            if st.session_state.get("snap") is not None:
                img, source = st.session_state.snap, "Vidéo"
                st.image(img, caption="Image capturée", width=340)
    else:
        src = st.radio("Source", ["✏️ Dessiner", "📁 Importer une image"], horizontal=True,
                       label_visibility="collapsed")
        multi = st.checkbox("Plusieurs lettres (écrire un mot) : décochez pour une seule lettre", value=True)
        spaces = multi and st.checkbox("Détecter les espaces entre les mots (écrire une phrase)", value=True)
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
                res = predict_sign(img) if mode == MODE_SIGN else predict_write(img, multi, from_canvas, size_thr, force, spaces, space_ratio)
            if res is None:
                st.warning("Aucun tracé détecté dans l'image.")
            else:
                res["source"] = source
                st.session_state.result = res
                st.session_state.history.insert(0, {
                    "Heure": datetime.now().strftime("%H:%M:%S"), "Mode": "Signes" if mode == MODE_SIGN else "Écriture",
                    "Source": source, "Résultat": res["text"], "Confiance (%)": round(res["conf"] * 100, 1)})
                st.session_state.history = st.session_state.history[:50]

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
    current = "" if word.endswith(" ") else word.split(" ")[-1]       # mot en cours de construction
    suggestions = suggest(current, WORDS) if current else []
    if suggestions:
        st.caption("💡 Suggestions de mots (cliquez pour remplacer le mot en cours)")
        for col, sug in zip(st.columns(len(suggestions)), suggestions):
            col.button(sug, key=f"sug_{sug}", on_click=apply_suggestion, args=(sug,))
    st.download_button("💾 Télécharger le texte", word, file_name="texte_signwrite.txt",
                       mime="text/plain", disabled=not word.strip())

st.markdown("---")
if st.session_state.history:
    st.subheader("Historique des prédictions")
    st.dataframe(pd.DataFrame(st.session_state.history[:10]), hide_index=True)

st.markdown(f'<div class="footer">{APP_NAME} · Projet de Deep Learning · TensorFlow / Keras · Streamlit</div>',
            unsafe_allow_html=True)
