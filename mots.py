"""
Suggestions de mots à partir d'une liste (mots.txt, un mot par ligne, '#' = commentaire).
Les accents sont ignorés pour la comparaison : « ete » propose « été », « ecole » propose « école ».
Ajoutez vos propres mots dans mots.txt. Aucune dépendance (bibliothèque standard uniquement).
"""
import difflib
import pathlib
import unicodedata


def _norm(w):
    w = unicodedata.normalize("NFD", w.lower())
    return "".join(c for c in w if unicodedata.category(c) != "Mn")


def load_words(path):
    """Renvoie un dictionnaire {forme sans accent : mot d'origine}."""
    index = {}
    p = pathlib.Path(path)
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            w = line.strip()
            if w and not w.startswith("#"):
                index.setdefault(_norm(w), w.lower())
    return index


def _apply_case(typed, word):
    if len(typed) > 1 and typed.isupper():
        return word.upper()
    if typed[:1].isupper():
        return word[:1].upper() + word[1:]
    return word


def suggest(typed, index, n=4):
    """Compléments (début de mot) puis mots proches (faute d'une lettre), sans le mot déjà tapé."""
    if not typed or not index:
        return []
    key = _norm(typed)
    prefix = sorted((k for k in index if k.startswith(key) and k != key), key=lambda k: (len(k), k))
    close = difflib.get_close_matches(key, list(index), n=n, cutoff=0.8)
    out = []
    for k in prefix + close:
        if k != key and index[k] not in out and len(out) < n:
            out.append(index[k])
    exact = index.get(key)
    if exact and exact != typed.lower() and exact not in out:   # même mot mais avec accents
        out.insert(0, exact)
    return [_apply_case(typed, w) for w in out[:n]]
