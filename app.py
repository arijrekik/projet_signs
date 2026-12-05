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
import time
from datetime import datetime

import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageDraw, ImageFont, ImageOps

from ecriture import AMBIGUOUS, add_accent, decide_case, letters_from_ink, to_ink, to_model_input
from mots import load_words, suggest

try:  # les graphiques des résultats sont optionnels (altair est installé avec Streamlit)
    import altair as alt
    ALT_OK = True
except Exception:
    ALT_OK = False

try:  # le dessin est optionnel
    from streamlit_drawable_canvas import st_canvas
    CANVAS_OK = True
except Exception:
    CANVAS_OK = False

try:  # la vidéo est optionnelle (pip install streamlit-webrtc av)
    import av
    from streamlit_webrtc import VideoProcessorBase, WebRtcMode, webrtc_streamer
    WEBRTC_OK = True
except Exception:
    WEBRTC_OK = False


class LiveSigns(VideoProcessorBase if WEBRTC_OK else object):
    """Analyse le flux vidéo en continu (une instance par visiteur).

    Environ cinq fois par seconde, la lettre est prédite sur l'image reçue et écrite dans un coin de la vidéo. Un signe
    est « validé » quand la même lettre reste prédite avec une confiance suffisante pendant `hold` secondes ; il est
    alors ajouté à `sequence`. Pour répéter une même lettre, il faut qu'une autre lettre (ou une confiance faible)
    apparaisse entre les deux, par exemple en baissant la main un instant."""

    def __init__(self, predict):
        self._predict = predict               # image RGB (ndarray) -> (probabilités, étiquettes)
        self.min_conf = 80.0                  # confiance minimale (%) pour valider un signe
        self.hold = 1.0                       # durée de maintien du signe (secondes)
        self.current = None                   # (lettre, confiance %) de la dernière image analysée
        self.sequence = []                    # signes validés : {"Heure", "Lettre", "Confiance (%)"}
        self.error = None                     # dernier message d'erreur d'analyse
        self.frames_in = 0                    # images reçues de la caméra
        self.n_pred = 0                       # images analysées avec succès
        self._last_pred = 0.0
        self._cand = None                     # (lettre, début, [confiances]) en cours de maintien
        self._locked = None                   # lettre déjà validée, encore tenue

    def recv(self, frame):
        arr = frame.to_ndarray(format="rgb24")
        self.frames_in += 1
        now = time.time()
        if now - self._last_pred >= 0.2:      # au plus ~5 analyses par seconde
            self._last_pred = now
            self._analyse(arr, now)
        return av.VideoFrame.from_ndarray(self._annotate(arr), format="rgb24")

    def _analyse(self, arr, now):
        try:
            probs, labels = self._predict(arr)
            k = int(np.argmax(probs))
            self.current = (labels[k], float(probs[k]) * 100)
            self.n_pred += 1
            self.error = None
            self._update(labels[k], float(probs[k]) * 100, now)
        except Exception as e:
            self.error = f"{type(e).__name__} : {e}"

    def _annotate(self, arr):
        """Écrit l'état dans un coin de la vidéo : lettre (vert : confiance suffisante, gris sinon) ou erreur (rouge)."""
        try:
            if self.error:
                txt, fill, size = "Erreur : " + self.error[:48], (185, 28, 28), 22
            elif self.current is None:
                txt, fill, size = "Analyse en cours…", (107, 114, 128), 28
            else:
                cur = self.current
                txt, size = f"{cur[0]}  {cur[1]:.0f} %", 44
                fill = (22, 163, 74) if cur[1] >= self.min_conf else (107, 114, 128)
            img = Image.fromarray(arr)
            d = ImageDraw.Draw(img)
            try:
                font = ImageFont.load_default(size=size)
            except TypeError:                 # anciennes versions de Pillow : police fixe
                font = ImageFont.load_default()
            box = d.textbbox((14, 10), txt, font=font)
            d.rectangle((box[0] - 8, box[1] - 6, box[2] + 8, box[3] + 6), fill=fill)
            d.text((14, 10), txt, fill=(255, 255, 255), font=font)
            return np.asarray(img)
        except Exception:
            return arr

    def _update(self, letter, conf, now):
        if conf < self.min_conf:              # main absente ou signe flou : on repart de zéro
            self._cand = self._locked = None
            return
        if letter == self._locked:            # signe déjà validé, toujours tenu
            return
        self._locked = None
        if self._cand is None or self._cand[0] != letter:
            self._cand = (letter, now, [conf])
            return
        self._cand[2].append(conf)
        if now - self._cand[1] >= self.hold:
            confs = self._cand[2]
            self.sequence.append({"Heure": datetime.now().strftime("%H:%M:%S"), "Lettre": letter,
                                  "Confiance (%)": round(sum(confs) / len(confs), 1)})
            self._locked, self._cand = letter, None


APP_NAME = "SignWrite"
IMG_SIZE = 224
BASE = pathlib.Path(__file__).parent
MODE_SIGN, MODE_WRITE = "🧏 Langue des signes (photo)", "✏️ Écriture manuscrite (dessin)"
AMBIG_TXT = ", ".join(sorted(AMBIGUOUS))   # liste affichée = liste réellement utilisée par le code

LOGO_PATH = BASE / "logo.png"
LOGO_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 130 130" width="{s}" height="{s}">'
    '<defs><linearGradient id="sw-g" x1="0" y1="0" x2="1" y2="1"><stop class="lg-s1" offset="0"/>'
    '<stop class="lg-s2" offset="1"/></linearGradient></defs>'
    '<rect class="lg-bg" x="1" y="1" width="128" height="128" rx="30" stroke-width="1.5"/>'
    '<g fill="url(#sw-g)"><rect x="30" y="34" width="14" height="44" rx="7"/><rect x="46" y="26" width="14" height="52" rx="7"/>'
    '<rect x="62" y="30" width="14" height="48" rx="7"/><rect x="78" y="40" width="14" height="38" rx="7"/>'
    '<rect x="30" y="62" width="62" height="36" rx="16"/>'
    '<rect x="16" y="62" width="14" height="30" rx="7" transform="rotate(-25 23 77)"/></g>'
    '<path class="lg-wave" d="M26 112Q48 102 64 112T104 110" fill="none" stroke-width="5" stroke-linecap="round"/></svg>')

st.set_page_config(page_title=f"{APP_NAME}", page_icon=str(LOGO_PATH) if LOGO_PATH.exists() else "✋", layout="wide",
                   initial_sidebar_state="collapsed")

# Design clair + sombre. Streamlit indique le thème actif par la propriété CSS "color-scheme" de .stApp
# (thème du système par défaut, ou choix de l'utilisateur dans le menu ⋮ > Settings). Chaque couleur est donnée
# en double avec light-dark(clair, sombre) : le design suit donc le thème, et les widgets natifs aussi
# (voir .streamlit/config.toml, qui définit les deux thèmes).
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:ital,opsz,wght@0,9..144,500;0,9..144,600;1,9..144,500&family=Inter:wght@400;500;600;700&display=swap');
.stApp{
  /* surfaces */
  --bg:light-dark(#F6F7FB,#0A0D14); --bg2:light-dark(#EDEFF7,#0E121B);
  --surface:light-dark(#FFFFFF,#121723); --surface2:light-dark(#FBFBFE,#171D2C); --surface-hover:light-dark(#EEF0FA,#1D2536);
  --line:light-dark(rgba(25,35,75,.10),rgba(255,255,255,.08)); --line2:light-dark(rgba(25,35,75,.19),rgba(255,255,255,.16));
  /* texte */
  --text:light-dark(#151A2B,#E9EDF6); --title:light-dark(#0E1324,#FFFFFF);
  --muted:light-dark(#5A647C,#9AA6BD); --faint:light-dark(#8A93A8,#6B778F);
  /* accents */
  --a1:light-dark(#4A5FE0,#7C9CFF); --a3:light-dark(#D6409F,#F08BC4);
  --g1:light-dark(#4A5FE0,#7C9CFF); --g2:light-dark(#8A5CF0,#B58CFF); --g3:light-dark(#E0489E,#F08BC4);
  --grad:linear-gradient(120deg,var(--g1) 0%,var(--g2) 55%,var(--g3) 100%);
  --on-grad:light-dark(#FFFFFF,#0A0D14);
  /* effets */
  --sh:light-dark(rgba(30,42,100,.10),rgba(0,0,0,.40)); --sh-big:light-dark(rgba(30,42,100,.14),rgba(0,0,0,.50));
  --hl:light-dark(rgba(255,255,255,.95),rgba(255,255,255,.05));
  --track:light-dark(rgba(25,35,75,.09),rgba(255,255,255,.07)); --hover:light-dark(rgba(25,35,75,.05),rgba(255,255,255,.05));
  --halo1:light-dark(rgba(74,95,224,.10),rgba(124,156,255,.14)); --halo2:light-dark(rgba(224,72,158,.07),rgba(240,139,196,.10));
  --ico-bg:light-dark(rgba(74,95,224,.10),rgba(124,156,255,.12)); --ico-bd:light-dark(rgba(74,95,224,.25),rgba(124,156,255,.28));
  --ico2-bg:light-dark(rgba(224,72,158,.09),rgba(240,139,196,.12)); --ico2-bd:light-dark(rgba(224,72,158,.25),rgba(240,139,196,.30));
  --sel-bg:light-dark(rgba(74,95,224,.10),rgba(124,156,255,.14)); --sel-bd:light-dark(rgba(74,95,224,.40),rgba(124,156,255,.45));
  --sel-tx:light-dark(#2A3AA8,#FFFFFF);
  --note-bg:light-dark(rgba(224,72,158,.07),rgba(240,139,196,.07)); --note-bd:light-dark(rgba(224,72,158,.25),rgba(240,139,196,.24));
  --note-tx:light-dark(#5E1A43,#F1D4E5); --note-b:light-dark(#3B0F29,#FFFFFF);
  --hero-top:light-dark(#FFFFFF,#151B2A); --hero-bot:light-dark(#EEF1FB,#0F1420);
  --logo-bg:light-dark(#FFFFFF,#131928); --logo-line:light-dark(#D5DAEE,#2A3350);
  --serif:'Fraunces',Georgia,'Times New Roman',serif;
  --sans:'Inter',system-ui,-apple-system,'Segoe UI',Roboto,sans-serif;
}
.lg-bg{fill:var(--logo-bg);stroke:var(--logo-line)}
.lg-s1{stop-color:var(--g1)} .lg-s2{stop-color:var(--g3)} .lg-wave{stroke:var(--g3)}

.stApp{
  background:
    radial-gradient(1100px 520px at 10% -8%,var(--halo1),transparent 60%),
    radial-gradient(900px 480px at 96% 0%,var(--halo2),transparent 55%),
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
::-webkit-scrollbar-thumb{background:var(--line2);border-radius:8px}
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
.st-key-topbar button[role="radio"]:hover,.st-key-topbar [data-testid^="stBaseButton-segmented"]:hover{color:var(--text) !important;background:var(--hover) !important}
.st-key-topbar button[aria-checked="true"],.st-key-topbar [data-testid="stBaseButton-segmented_controlActive"]{
  background:var(--sel-bg) !important;border-color:var(--sel-bd) !important;color:var(--sel-tx) !important}
.st-key-topbar [data-testid="stColumn"]:last-child{align-items:flex-end}
.st-key-topbar [data-testid="stButtonGroup"],.st-key-topbar [data-baseweb="button-group"]{background:transparent !important;border:0 !important;gap:.25rem;justify-content:flex-end}

/* ---- Accueil ---- */
.hero{position:relative;overflow:hidden;display:flex;align-items:center;justify-content:space-between;gap:2rem;
  padding:3rem 3rem;margin-bottom:1.6rem;border-radius:26px;border:1px solid var(--line2);
  background:
    radial-gradient(620px 280px at 100% 0%,var(--halo2),transparent 60%),
    radial-gradient(720px 340px at 0% 100%,var(--halo1),transparent 60%),
    linear-gradient(180deg,var(--hero-top),var(--hero-bot));
  box-shadow:0 28px 70px var(--sh-big),inset 0 1px 0 var(--hl)}
.eyebrow{display:inline-block;font-size:.74rem;font-weight:600;letter-spacing:.16em;text-transform:uppercase;
  color:var(--a1);border:1px solid var(--ico-bd);background:var(--ico-bg);
  padding:.32rem .8rem;border-radius:999px;margin-bottom:1.1rem}
.hero-title{font-family:var(--serif);font-size:3.9rem;font-weight:600;line-height:1.04;letter-spacing:-.025em;color:var(--title)}
.hero-title em{font-style:italic;background:var(--grad);-webkit-background-clip:text;background-clip:text;
  -webkit-text-fill-color:transparent;padding-right:.06em}
.hero-sub{color:var(--muted);font-size:1.14rem;margin-top:1rem;max-width:34rem;line-height:1.6}
.hero-logo{flex:0 0 auto;filter:drop-shadow(0 12px 30px var(--halo1))}
@media (max-width:760px){.hero{flex-direction:column-reverse;align-items:flex-start;padding:2rem 1.5rem}.hero-title{font-size:2.7rem}}

.page-head{padding:.1rem 0 .2rem 0;margin-bottom:1.2rem}
.page-head .t{font-family:var(--serif);font-size:2.1rem;font-weight:600;color:var(--text);letter-spacing:-.02em}
.page-head .t::after{content:"";display:block;width:3.2rem;height:3px;border-radius:3px;background:var(--grad);margin-top:.5rem}
.page-head .s{color:var(--muted);margin-top:.5rem}

.card,.feat,.stat{background:linear-gradient(180deg,var(--surface),var(--surface2));border:1px solid var(--line);
  border-radius:18px;box-shadow:inset 0 1px 0 var(--hl),0 14px 34px var(--sh)}
.card{padding:1.2rem 1.4rem}
.feat{position:relative;overflow:hidden;padding:1.5rem 1.5rem 1.4rem;height:100%;min-height:14rem;transition:transform .2s ease,border-color .2s ease}
.feat:hover{transform:translateY(-3px);border-color:var(--line2)}
.feat::before{content:"";position:absolute;left:0;right:0;top:0;height:2px;background:var(--grad)}
.feat .ico{width:2.6rem;height:2.6rem;border-radius:13px;display:flex;align-items:center;justify-content:center;
  font-size:1.25rem;margin-bottom:.9rem;background:var(--ico-bg);border:1px solid var(--ico-bd)}
.feat.pink .ico{background:var(--ico2-bg);border-color:var(--ico2-bd)}
.feat h4{margin:.1rem 0 .5rem 0;font-size:1.12rem;font-weight:600;color:var(--text) !important}
.feat p{color:var(--muted) !important;margin:0;font-size:.96rem;line-height:1.6}
.stat{padding:1rem 1rem;text-align:center}
.stat b{display:block;font-family:var(--serif);font-size:2.2rem;font-weight:600;line-height:1.15;
  background:var(--grad);-webkit-background-clip:text;background-clip:text;-webkit-text-fill-color:transparent}
.stat span{color:var(--muted) !important;font-size:.88rem}

.step{display:flex;gap:1rem;align-items:flex-start;margin:.85rem 0}
.step i{flex:0 0 2.2rem;height:2.2rem;border-radius:50%;background:var(--grad);color:var(--on-grad);font-style:normal;
  font-weight:700;display:flex;align-items:center;justify-content:center;box-shadow:0 6px 18px var(--halo1)}
.step div{color:var(--muted) !important;line-height:1.6;padding-top:.1rem}
.step div b{color:var(--text) !important;font-weight:600}
.note{border:1px solid var(--note-bd);border-left:3px solid var(--a3);background:var(--note-bg);
  border-radius:12px;padding:.85rem 1.1rem;color:var(--note-tx) !important}
.note b{color:var(--note-b) !important}

/* ---- Résultat ---- */
.letter{font-family:var(--serif);font-weight:600;line-height:1.05;background:var(--grad);
  -webkit-background-clip:text;background-clip:text;-webkit-text-fill-color:transparent}
.conf{font-size:1.05rem;font-weight:500;color:var(--muted) !important;margin-top:.3rem}
.row{display:flex;align-items:center;gap:.8rem;margin:.45rem 0}
.row b{width:1.6rem;font-size:1.1rem;color:var(--text) !important}
.bar-wrap{flex:1;background:var(--track);border-radius:8px;height:8px;overflow:hidden}
.bar{height:8px;border-radius:8px;background:var(--grad)}
.row span{width:4.5rem;text-align:right;font-variant-numeric:tabular-nums;color:var(--muted) !important;font-size:.92rem}
.word{font-family:'JetBrains Mono',ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;font-size:2rem;letter-spacing:.3rem;
  min-height:3.5rem;color:var(--text) !important;padding:.55rem 1.1rem;border-radius:14px;
  border:1px dashed var(--line2);background:var(--bg2);word-break:break-word}
.small{color:var(--muted) !important;font-size:.92rem}
.footer{color:var(--faint) !important;font-size:.84rem;text-align:center;padding:1.6rem 0 .4rem 0}
.contact{margin-top:2.4rem;padding:1.6rem 1.6rem 1.2rem;border-radius:18px;border:1px solid var(--line);position:relative;overflow:hidden;
  background:linear-gradient(180deg,var(--surface),var(--surface2))}
.contact::before{content:"";position:absolute;left:0;right:0;top:0;height:2px;background:var(--grad)}
.contact h4{margin:0 0 1rem 0;font-family:var(--serif);font-size:1.25rem;font-weight:600;color:var(--text) !important}
.contact-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:1rem}
.contact-item{display:flex;align-items:center;gap:.75rem;padding:.7rem .8rem;border-radius:14px;text-decoration:none !important;
  border:1px solid transparent;transition:background .2s ease,border-color .2s ease}
.contact-item:hover{background:var(--hover);border-color:var(--line2)}
.contact-ico{flex:none;width:2.4rem;height:2.4rem;border-radius:12px;display:flex;align-items:center;justify-content:center;
  background:var(--ico-bg);border:1px solid var(--ico-bd);font-size:1.1rem}
.contact-txt{display:flex;flex-direction:column;min-width:0}
.contact-txt small{color:var(--faint);font-size:.74rem;text-transform:uppercase;letter-spacing:.06em}
.contact-txt b{color:var(--text);font-weight:500;font-size:.95rem;overflow-wrap:anywhere}

/* ---- Boutons ---- */
div.stButton>button,div.stDownloadButton>button,[data-testid="stFileUploaderDropzone"] button{
  border-radius:12px;border:1px solid var(--line2);background:var(--surface);color:var(--text);
  font-weight:500;transition:all .15s ease;box-shadow:0 1px 2px var(--sh)}
div.stButton>button:hover,div.stDownloadButton>button:hover{border-color:var(--a1);background:var(--surface-hover);color:var(--text)}
div.stButton>button p,div.stDownloadButton>button p{color:inherit !important}
div.stButton>button[kind="primary"],button[data-testid="stBaseButton-primary"]{
  background:var(--grad) !important;border:0 !important;color:var(--on-grad) !important;font-weight:600;
  box-shadow:0 8px 24px var(--halo1)}
div.stButton>button[kind="primary"]:hover,button[data-testid="stBaseButton-primary"]:hover{filter:brightness(1.08);transform:translateY(-1px)}
div.stButton>button[kind="primary"] p,button[data-testid="stBaseButton-primary"] p{color:var(--on-grad) !important}
div.stButton>button:disabled,div.stDownloadButton>button:disabled{opacity:.4}

/* ---- Widgets Streamlit ---- */
[data-testid="stExpander"] details{background:var(--surface) !important;border:1px solid var(--line) !important;border-radius:14px !important}
[data-testid="stFileUploaderDropzone"]{background:var(--surface) !important;border:1px dashed var(--line2) !important;border-radius:14px}
[data-testid="stFileUploaderDropzone"] *{color:var(--muted)}
[data-testid="stFileUploaderDropzone"] button{color:var(--text)}
button[role="tab"]{color:var(--muted) !important}
button[role="tab"][aria-selected="true"]{color:var(--text) !important}
[data-testid="stDataFrame"]{border:1px solid var(--line);border-radius:14px;overflow:hidden}
[data-testid="stAlert"]{border-radius:12px}
[data-testid="stCameraInput"]{border-radius:14px;overflow:hidden}
.tbl-wrap{border:1px solid var(--line);border-radius:14px;overflow-x:auto;background:var(--surface)}
.tbl{width:100%;border-collapse:collapse;font-size:.92rem}
.tbl th,.tbl td{text-align:left !important;padding:.55rem .85rem;color:var(--text) !important;border-bottom:1px solid var(--line)}
.tbl th{background:var(--bg2);color:var(--muted) !important;font-weight:500}
.tbl tr:last-child td{border-bottom:0}
/* éléments natifs de Streamlit : couleurs liées à notre thème (utile quand le thème est forcé par la bascule) */
[data-testid="stToolbar"] button,[data-testid="stMainMenu"] button,[data-testid="stToolbar"] svg{color:var(--text) !important}
[data-testid="stSpinner"],[data-testid="stSpinner"] *{color:var(--muted) !important}
/* alertes (st.success / warning / info / error) */
.stApp{--ok-bg:light-dark(#E6F6EE,#0E2F24); --ok-tx:light-dark(#14573A,#7ED5B0);
  --wa-bg:light-dark(#FFF4DA,#3A2E0E); --wa-tx:light-dark(#7A5200,#F5CF73);
  --in-bg:light-dark(#E7EFFD,#10294A); --in-tx:light-dark(#1E4A8F,#8FB8F5);
  --er-bg:light-dark(#FDE9E9,#3B1518); --er-tx:light-dark(#8B1D1D,#F5A3A3)}
[data-testid="stAlertContainer"]{border-radius:12px}
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentSuccess"]){background:var(--ok-bg) !important;color:var(--ok-tx) !important}
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentWarning"]){background:var(--wa-bg) !important;color:var(--wa-tx) !important}
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentInfo"]){background:var(--in-bg) !important;color:var(--in-tx) !important}
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentError"]){background:var(--er-bg) !important;color:var(--er-tx) !important}
[data-testid="stAlertContainer"] [data-testid="stMarkdownContainer"] p{color:inherit !important}
/* boutons radio, cases à cocher, fichier importé, icônes d'aide */
[data-testid="stRadioOption"]:not(:has(input:checked)) > div > div:first-child{background:var(--surface) !important;border-color:var(--line2) !important}
[data-testid="stCheckbox"] label:not(:has(input:checked)) > div:not([data-testid]){background:var(--surface) !important;border-color:var(--line2) !important}
[data-testid="stFileChips"] div{background:var(--bg2) !important;border-radius:10px}
[data-testid="stFileChips"] *{color:var(--text) !important}
[data-testid="stTooltipIcon"] svg{color:var(--muted) !important;opacity:1 !important}
iframe[title*="canvas"]{border-radius:14px;border:1px solid var(--line2);box-shadow:0 14px 34px var(--sh);background:#fff}
</style>
""", unsafe_allow_html=True)


# ----------------------------- Résultats mesurés du modèle des signes -----------------------------
HIGH_CONF = 90        # au-dessus : « confiance élevée » ; la limite basse (« incertain ») se règle dans l'application


def wilson(k, n, z=1.96):
    """Intervalle de confiance à 95 % d'une proportion k/n (utile : peu de photos de test)."""
    if n == 0:
        return 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * (p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5 / d
    return c - h, c + h


def _lettres(par_lettre):
    """Justesse par lettre en % (le fichier peut contenir des fractions 0-1 ou des pourcentages)."""
    vals = {str(l): float(v) for l, v in par_lettre.items()}
    k = 100 if vals and max(vals.values()) <= 1 else 1
    return {l: v * k for l, v in sorted(vals.items())}


@st.cache_data
def load_sign_eval():
    """Lit resultats_signes.json (produit par l'évaluation sur vos photos). Renvoie None s'il est absent ou illisible :
    l'application fonctionne alors sans chiffres. Les textes suivent ainsi toujours la dernière évaluation."""
    try:
        r = json.loads((BASE / "resultats_signes.json").read_text(encoding="utf-8"))
        n, acc = int(r["photos"]), float(r["accuracy"])
        wrong = {}
        for _, pred in r.get("erreurs", []):
            wrong[pred] = wrong.get(pred, 0) + 1
        top_wrong = max(wrong.items(), key=lambda kv: kv[1]) if wrong else None
        bins = [(str(b[0]), int(b[1]), float(b[2])) for b in r.get("par_tranche", [])]
        lo, hi = wilson(round(acc * n), n)
        return {"n": n, "acc": acc * 100, "k": round(acc * n), "lo": lo * 100, "hi": hi * 100,
                "top3": float(r.get("top3", 0)) * 100, "bins": bins,
                "top_wrong": top_wrong, "n_err": len(r.get("erreurs", [])),
                "zero": [l for l, v in r.get("par_lettre", {}).items() if v == 0],
                "lettres": _lettres(r.get("par_lettre", {})),
                "courbe": [(float(c[0]), float(c[1]), float(c[2])) for c in r.get("courbe_seuil", [])]}
    except Exception:
        return None


SIGN_EVAL = load_sign_eval()


def confidence_level(conf_pct, low):
    """'high' (≥ 90 %), 'mid' (entre le seuil réglé et 90 %) ou 'low' (sous le seuil)."""
    return "high" if conf_pct >= HIGH_CONF else "mid" if conf_pct >= low else "low"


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


def predict_live(arr):
    """Prédiction sur une image du flux vidéo (appelée depuis le fil d'analyse : aucune fonction Streamlit ici)."""
    return sign_probs(Image.fromarray(arr))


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
    tw = SIGN_EVAL["top_wrong"] if SIGN_EVAL else None
    if hint is None and tw and bars[0][0] == tw[0] and bars[0][1] * 100 < HIGH_CONF:
        hint = (f"Sur nos photos de test, le modèle répond souvent « {tw[0]} » quand il se trompe "
                f"({tw[1]} erreurs sur {SIGN_EVAL['n_err']}). Comparez avec les deux autres propositions.")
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
THEME_LIGHT, THEME_DARK = "☀️ Clair", "🌙 Sombre"
THEME_CHOICES = ["Auto", THEME_LIGHT, THEME_DARK]
st.session_state.setdefault("page", PAGE_HOME)


# ----------------------------- Contact (pied de page des 3 pages) -----------------------------
# À MODIFIER : mettez vos vraies coordonnées. Une valeur vide ("") masque la ligne correspondante.
# Attention : l'application est publique, tout ce qui est écrit ici est visible par tous les visiteurs.
CONTACT = {
    "email": "rekik.arij@gmail.com",
    "tel": "+216 50 331 500",
    "lieu": "Sfax, Tunisie",
}


def render_footer():
    """Bloc de contact + ligne de crédits, affiché en bas de chaque page."""
    c = CONTACT
    items = []
    if c.get("email"):
        items.append(("✉️", "E-mail", c["email"], f"mailto:{c['email']}"))
    if c.get("tel"):
        items.append(("📞", "Téléphone", c["tel"], "tel:" + "".join(ch for ch in c["tel"] if ch.isdigit() or ch == "+")))
    if c.get("lieu"):
        items.append(("📍", "Localisation", c["lieu"], "https://www.google.com/maps/search/?api=1&query=" + c["lieu"].replace(" ", "+")))
    if items:
        cells = "".join(
            f'<a class="contact-item" href="{href}" target="_blank" rel="noopener noreferrer">'
            f'<span class="contact-ico">{ico}</span><span class="contact-txt"><small>{label}</small><b>{value}</b></span></a>'
            for ico, label, value, href in items)
        st.markdown(f'<div class="contact"><h4>Nous contacter</h4><div class="contact-grid">{cells}</div></div>',
                    unsafe_allow_html=True)
    st.markdown(f'<div class="footer">{APP_NAME} · Projet de Deep Learning · TensorFlow / Keras · Streamlit</div>',
                unsafe_allow_html=True)


def md(text):
    st.markdown(textwrap.dedent(text))


def show_table(df):
    """Tableau HTML : ses couleurs suivent le thème de l'application (st.dataframe, dessiné en canvas, suit celui de Streamlit)."""
    html = df.to_html(index=False, border=0, classes="tbl").replace("\n", "")
    st.markdown(f'<div class="tbl-wrap">{html}</div>', unsafe_allow_html=True)


BLUE, PINK = "#2563EB", "#DB2777"


def chart_tranches(bins):
    """Justesse par tranche de confiance (barres)."""
    df = pd.DataFrame({"Tranche": [b[0] for b in bins], "Photos": [b[1] for b in bins],
                       "Justesse": [b[2] for b in bins]})
    df["Texte"] = [f"{j:.0f} % ({n})" for n, j in zip(df["Photos"], df["Justesse"])]
    base = alt.Chart(df).encode(x=alt.X("Tranche:N", sort=list(df["Tranche"]), title="Tranche de confiance",
                                        axis=alt.Axis(labelAngle=0)),
                                y=alt.Y("Justesse:Q", scale=alt.Scale(domain=[0, 115]), title="Justesse (%)",
                                        axis=alt.Axis(values=[0, 25, 50, 75, 100])),
                                tooltip=["Tranche", "Photos", alt.Tooltip("Justesse:Q", format=".1f")])
    bars = base.mark_bar(color=BLUE, size=46)
    labels = base.mark_text(dy=-8, fontSize=12).encode(text="Texte:N")
    return (bars + labels).properties(height=280)


def chart_seuil(courbe, seuil_defaut):
    """Courbe du seuil : justesse des résultats conservés et part de résultats conservés."""
    df = pd.DataFrame(courbe, columns=["Seuil", "Justesse des résultats conservés", "Part de résultats conservés"])
    long = df.melt("Seuil", var_name="Mesure", value_name="Valeur")
    bas = max(0, int(long["Valeur"].min() // 10 * 10) - 10)
    lignes = alt.Chart(long).mark_line(point=True, strokeWidth=2.5).encode(
        x=alt.X("Seuil:Q", title="Seuil de confiance (%)", scale=alt.Scale(domain=[30, 95])),
        y=alt.Y("Valeur:Q", title="%", scale=alt.Scale(domain=[bas, 100])),
        color=alt.Color("Mesure:N", legend=alt.Legend(orient="bottom", title=None),
                        scale=alt.Scale(domain=["Justesse des résultats conservés", "Part de résultats conservés"],
                                        range=[BLUE, PINK])),
        strokeDash=alt.StrokeDash("Mesure:N", legend=None,
                                  scale=alt.Scale(domain=["Justesse des résultats conservés", "Part de résultats conservés"],
                                                  range=[[1, 0], [6, 4]])),
        tooltip=["Mesure", "Seuil", alt.Tooltip("Valeur:Q", format=".1f")])
    regle = alt.Chart(pd.DataFrame({"Seuil": [seuil_defaut]})).mark_rule(strokeDash=[3, 3], color="#8891b0").encode(x="Seuil:Q")
    return (lignes + regle).properties(height=280)


def chart_lettres(lettres):
    """Justesse par lettre : en rose, les lettres sous 70 %."""
    df = pd.DataFrame({"Lettre": list(lettres), "Justesse": list(lettres.values())})
    return alt.Chart(df).mark_bar(size=16).encode(
        x=alt.X("Lettre:N", sort=list(df["Lettre"]), title=None, axis=alt.Axis(labelAngle=0)),
        y=alt.Y("Justesse:Q", scale=alt.Scale(domain=[0, 100]), title="Justesse (%)", axis=alt.Axis(values=[0, 50, 100])),
        color=alt.condition(alt.datum.Justesse < 70, alt.value(PINK), alt.value(BLUE)),
        tooltip=["Lettre", alt.Tooltip("Justesse:Q", format=".0f")]).properties(height=240)


def show_chart(chart):
    """Affiche un graphique Altair en pleine largeur (compatible avec les anciennes et nouvelles versions de Streamlit)."""
    try:
        st.altair_chart(chart, width="stretch")
    except TypeError:
        st.altair_chart(chart, use_container_width=True)


def live_panel(proc):
    """Affichage en direct : lettre en cours et signes détectés. Se rafraîchit seul tant que la vidéo tourne."""
    if proc is not None:
        st.session_state.live_seq = list(proc.sequence)     # copie conservée après le bouton STOP
    seq = st.session_state.get("live_seq", [])
    texte = "".join(s["Lettre"] for s in seq)
    if proc is not None:
        if proc.error:
            st.warning(f"Analyse impossible : {proc.error}")
        elif proc.current is None:
            st.caption("En attente de la première image…")
        else:
            lettre, conf = proc.current
            ok = conf >= proc.min_conf
            st.markdown(f'<div class="letter" style="font-size:4rem">{lettre if ok else "…"}</div>'
                        f'<div class="conf">{conf:.0f} % de confiance</div>', unsafe_allow_html=True)
            st.caption("Maintenez le signe pour le valider." if ok else
                       "Confiance insuffisante : rapprochez la main, fond uni, bonne lumière.")
    if proc is not None:
        st.caption(f"Flux : {proc.frames_in} images reçues, {proc.n_pred} analysées.")
    st.markdown("**Signes détectés :** " + (f"`{texte}`" if texte else "aucun pour l'instant"))
    if seq:
        show_table(pd.DataFrame(seq[-8:][::-1]))
    c1, c2 = st.columns(2)
    if c1.button("➕ Ajouter à mon texte", key="live_add", disabled=not seq):
        st.session_state.word += texte
        if proc is not None:
            proc.sequence = []
        st.session_state.live_seq = []
        st.rerun()
    if c2.button("🗑️ Effacer la liste", key="live_clear", disabled=not seq):
        if proc is not None:
            proc.sequence = []
        st.session_state.live_seq = []
        st.rerun()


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
    st.write("")
    k1, k2, k3, k4 = st.columns(4)
    for col, big, small in ((k1, "26", "lettres de la langue des signes"), (k2, "52", "classes d'écriture (A-Z, a-z)"),
                            (k3, "13", "accents français détectés"), (k4, "2", "modèles de Deep Learning")):
        col.markdown(f'<div class="stat"><b>{big}</b><span>{small}</span></div>', unsafe_allow_html=True)
    st.write("")
    st.subheader("Ce que vous pouvez faire")
    c1, c2, c3 = st.columns(3, gap="medium")
    c1.markdown('<div class="feat"><div class="ico">🧏</div><h4>Langue des signes</h4><p>Importez une photo ou utilisez la webcam. '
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
le résultat est classé « confiance élevée », « probable » ou « incertain » selon la confiance.</div></div>
<div class="step"><i>3</i><div><b>Composez votre texte.</b> Ajoutez la lettre, utilisez les suggestions, effacez ou téléchargez.</div></div>
""", unsafe_allow_html=True)
    st.write("")
    st.button("Commencer le test", type="primary", on_click=go_test)


def render_about():
    st.markdown('<div class="page-head"><div class="t">À propos de SignWrite</div>'
                '<div class="s">L\'application, les modèles utilisés et la façon de lire la confiance.</div></div>',
                unsafe_allow_html=True)
    t1, t2, t3 = st.tabs(["L'application", "Les modèles", "La confiance"])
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
        - **Pourquoi MobileNetV2** : léger et rapide, adapté à un hébergement gratuit. Le transfert
          d'apprentissage permet de s'entraîner avec peu de données, mais la qualité dépend de la variété des photos
          d'entraînement (fonds, éclairages, personnes) : voir les résultats mesurés dans l'onglet « La confiance ».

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
        md(f"""
        ### Ce que mesure la confiance
        Le pourcentage affiché est la **probabilité que le modèle attribue à la lettre proposée** (sortie softmax).
        Il indique à quel point le modèle « hésite » entre les lettres. **Ce n'est pas une garantie** que la lettre
        soit correcte : un modèle peut se tromper avec une confiance élevée, notamment sur des images très
        différentes de celles de son entraînement (fond chargé, faible lumière, main décentrée).

        ### Trois niveaux de confiance
        La limite basse est réglable dans le menu de la page de test (60 % par défaut) ; la limite haute est fixe ({HIGH_CONF} %).
        """)
        show_table(pd.DataFrame({
            "Confiance": [f"≥ {HIGH_CONF} %", f"du seuil à {HIGH_CONF} %", "< seuil"],
            "Niveau": ["Confiance élevée", "Probable", "Incertain"],
            "Conseil": ["Vérifier tout de même visuellement", "À vérifier ; regarder les autres propositions",
                        "Reprendre une image plus nette (fond uni, bon contraste)"]}))
        ev = SIGN_EVAL
        if ev:
            md(f"""
        ### Résultats mesurés : langue des signes
        Évaluation sur **{ev['n']} photos personnelles** (hors base d'entraînement).
        - **Justesse** : {ev['acc']:.1f} % ({ev['k']} sur {ev['n']}). Avec si peu de photos, la marge d'erreur est large :
          la vraie valeur se situe vraisemblablement entre {ev['lo']:.0f} % et {ev['hi']:.0f} %.
        - **Bonne lettre dans le top 3** : {ev['top3']:.1f} %.
        - **Lettres jamais reconnues** : {', '.join(ev['zero']) or 'aucune'} (très peu de photos par lettre : à interpréter avec prudence).
        - **Lettre donnée à tort le plus souvent** : {ev['top_wrong'][0] if ev['top_wrong'] else '-'}
          ({ev['top_wrong'][1] if ev['top_wrong'] else 0} erreurs sur {ev['n_err']}).

        **La confiance reste un bon indicateur** : plus elle est élevée, plus la réponse est souvent juste.
        """)
            show_table(pd.DataFrame({"Confiance": [b[0] for b in ev["bins"]], "Photos": [b[1] for b in ev["bins"]],
                                     "Justesse (%)": [round(b[2]) for b in ev["bins"]]}))
            hi_acc = ev["bins"][-1][2] if ev["bins"] else None
            md(f"""
        {f"Même au-dessus de {HIGH_CONF} %, {100 - hi_acc:.0f} % des réponses étaient fausses : " if hi_acc is not None else ""}ces niveaux aident à choisir
        quoi vérifier, ils ne garantissent rien. Pour progresser, il faut surtout des **photos d'entraînement plus
        variées**, pas seulement davantage de photos de test.
        """)
        if ev and ALT_OK:
            md(f"""
        ### Les courbes de la mesure
        Ces graphiques sont calculés sur les **{ev['n']} photos de test**, après l'entraînement : ce ne sont pas des
        courbes d'entraînement. Survolez-les pour voir les valeurs.
        """)
            gauche, droite = st.columns(2, gap="large")
            with gauche:
                st.markdown("**Justesse par tranche de confiance**")
                show_chart(chart_tranches(ev["bins"]))
                st.caption("Plus la confiance est élevée, plus la réponse est souvent juste. Entre parenthèses : "
                           "le nombre de photos de la tranche (les tranches à peu de photos sont peu précises).")
            with droite:
                if ev["courbe"]:
                    st.markdown("**Seuil de confiance : un compromis**")
                    show_chart(chart_seuil(ev["courbe"], 60))
                    st.caption("Plus le seuil monte, plus les résultats conservés sont justes, mais moins l'application "
                               "répond. Trait pointillé : seuil par défaut (60 %).")
            if ev["lettres"]:
                st.markdown("**Justesse par lettre**")
                show_chart(chart_lettres(ev["lettres"]))
                st.caption("En rose : lettres sous 70 %. Très peu de photos par lettre : chaque barre reste approximative.")
        md("""
        ### Pour un mot ou une phrase
        La confiance affichée est celle de la **lettre la moins sûre** ; le détail lettre par lettre est donné
        dans le graphique des résultats.

        ### Comment la fiabilité est évaluée
        - **Écriture** : jeu de test officiel d'EMNIST, accuracy avec casse (A différent de a) et sans tenir compte
          de la casse, matrice de confusion.
        - **Signes** : photos personnelles hors base d'entraînement, justesse, présence de la bonne lettre dans
          le top 3, matrice de confusion et justesse par tranche de confiance.
        - **Confiance** : justesse par tranche de confiance et choix du seuil.
        """)
    st.write("")
    st.button("Essayer l'application", type="primary", on_click=go_test)


# ----------------------------- Navigation (en haut) -----------------------------
st.session_state.setdefault("_last_page", st.session_state.page)
with st.container(key="topbar"):
    head_brand, head_nav, head_theme = st.columns([1.1, 2, 1.1], vertical_alignment="bottom")
    with head_brand:
        st.markdown('<div class="brand-box" style="display:flex;align-items:center;gap:.6rem">' + LOGO_SVG.format(s=44) +
                    '<div class="brand">Sign<span>Write</span></div></div>', unsafe_allow_html=True)
    with head_nav:
        st.segmented_control("Navigation", [PAGE_HOME, PAGE_TEST, PAGE_ABOUT], key="page",
                             label_visibility="collapsed", on_change=keep_page)
    with head_theme:
        st.segmented_control("Thème", THEME_CHOICES, key="theme_mode", default="Auto",
                             label_visibility="collapsed", help="Auto : suit le thème de votre appareil.")
theme_mode = st.session_state.get("theme_mode") or "Auto"      # None (choix désélectionné) = Auto
if theme_mode != "Auto":       # thème forcé : on impose color-scheme, dont dépendent toutes les couleurs (light-dark)
    st.markdown(f"<style>.stApp{{color-scheme:{'light' if theme_mode == THEME_LIGHT else 'dark'} !important}}</style>",
                unsafe_allow_html=True)
page = st.session_state.page
if page == PAGE_HOME:
    render_home()
    render_footer()
    st.stop()
if page == PAGE_ABOUT:
    render_about()
    render_footer()
    st.stop()

# ----------------------------- Page de test : réglages -----------------------------
st.markdown('<div class="page-head"><div class="t">Tester l\'application</div>'
            '<div class="s">Fournissez une image, lancez l\'analyse, puis composez votre texte.</div></div>',
            unsafe_allow_html=True)
mode = st.radio("Mode", [MODE_SIGN, MODE_WRITE], horizontal=True, label_visibility="collapsed")
with st.expander("⚙️ Réglages et conseils"):
    threshold = st.slider("Seuil « incertain » (%)", 30, 95, 60,
                          help=f"En dessous : résultat incertain. Entre ce seuil et {HIGH_CONF} % : probable, à vérifier. "
                               f"À partir de {HIGH_CONF} % : confiance élevée.")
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
    live_mode = False       # vrai : mode vidéo, les signes sont détectés en continu
    auto_run = False        # vrai : l'analyse démarre toute seule (nouvelle photo de webcam), sans cliquer sur le bouton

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
            auto = st.checkbox("Analyser automatiquement après la photo", value=True, key="auto_cam")
            f = st.camera_input("Photo de votre main", key="cam_signes", label_visibility="collapsed")
            if f is not None:
                img, source = Image.open(f), "Webcam"
                sig = hash(f.getvalue())                              # identifie la photo : une analyse par nouvelle photo
                auto_run = auto and st.session_state.get("_cam_sig") != sig
                st.session_state["_cam_sig"] = sig
        else:
            live_mode = True
            st.caption("Cliquez sur START, faites un signe et maintenez-le environ une seconde : chaque signe stable est "
                       "ajouté à la liste, jusqu'au clic sur STOP. Pour répéter la même lettre, baissez la main un instant.")
            s1, s2 = st.columns(2)
            min_conf = s1.slider("Confiance minimale (%)", 50, 95, 80, key="live_conf",
                                 help="Un signe n'est validé que si le modèle est au moins aussi sûr de lui.")
            hold = s2.slider("Maintien du signe (secondes)", 0.5, 3.0, 1.0, 0.1, key="live_hold",
                             help="Durée pendant laquelle la même lettre doit rester prédite pour être validée.")
            ctx = webrtc_streamer(
                key="video_signes", mode=WebRtcMode.SENDRECV, video_processor_factory=lambda: LiveSigns(predict_live),
                media_stream_constraints={"video": True, "audio": False}, async_processing=True,
                rtc_configuration={"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]})
            proc = ctx.video_processor if ctx.state.playing else None
            if proc is not None:
                proc.min_conf, proc.hold = float(min_conf), float(hold)
                if st.session_state.get("_live_id") != id(proc):         # nouvelle vidéo : on repart d'une liste vide
                    st.session_state["_live_id"] = id(proc)
                    st.session_state.live_seq = []
            st.fragment(live_panel, run_every=0.4 if proc is not None else None)(proc)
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
    if live_mode:
        st.caption("En mode vidéo, il n'y a rien à lancer : les signes sont détectés pendant que la caméra tourne.")
    elif st.button("🔍 Lancer la prédiction", type="primary") or auto_run:
        if img is None:
            st.warning("Ajoutez d'abord une image ou un dessin.")
        else:
            with st.spinner("Analyse en cours…"):
                res = predict_sign(img) if mode == MODE_SIGN else predict_write(img, multi, from_canvas, size_thr, force, spaces, space_ratio)
            if res is None:
                st.warning("Aucun tracé détecté dans l'image.")
            else:
                res["source"] = source
                res["mode"] = mode
                st.session_state.result = res
                st.session_state.history.insert(0, {
                    "Heure": datetime.now().strftime("%H:%M:%S"), "Mode": "Signes" if mode == MODE_SIGN else "Écriture",
                    "Source": source, "Résultat": res["text"], "Confiance (%)": round(res["conf"] * 100, 1)})
                st.session_state.history = st.session_state.history[:50]

# ----------------------------- Colonne droite -----------------------------
with right:
    st.subheader("3. Résultat")
    res = st.session_state.result
    if res is not None and res.get("mode") != mode:      # résultat d'un autre mode : on ne l'affiche pas
        res = None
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
        level = confidence_level(res["conf"] * 100, threshold)
        if level == "high":
            st.success("Confiance élevée.")
        elif level == "mid":
            st.info("Résultat probable : vérifiez-le visuellement.")
        else:
            st.warning("Résultat incertain : essayez avec une image plus nette (fond uni, bon contraste).")
        ev = SIGN_EVAL if mode == MODE_SIGN else None           # chiffres mesurés : valables pour les signes seulement
        if ev:
            if level == "high" and ev["bins"]:
                _, n90, acc90 = ev["bins"][-1]
                st.caption(f"Sur nos {ev['n']} photos de test, {acc90:.0f} % des réponses à plus de {HIGH_CONF} % de "
                           f"confiance étaient justes ({n90} photos) : gardez un œil critique.")
            else:
                st.caption(f"Sur nos {ev['n']} photos de test, la bonne lettre figurait dans les 3 propositions "
                           f"dans {ev['top3']:.0f} % des cas : regardez aussi les deux autres lettres.")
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
    show_table(pd.DataFrame(st.session_state.history[:10]))

render_footer()
