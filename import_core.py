"""Import de pronostics d'autres applications (CSV : date, league, home, away, source, score).

Les noms d'équipes sont rapprochés de ceux déjà présents dans le suivi (même jour, à 1 jour près),
pour éviter les doublons quand deux sources écrivent « Man United » et « Manchester Utd ».
"""
import difflib
import re
import unicodedata

import pandas as pd

import suivi_core as sc

SRC_ALIASES = {"forebet": "forebet", "soccervista": "soccervista", "scoreanalyse": "scoreanalyse",
               "scoreanalysis": "scoreanalyse", "betscore": "betscore"}
MIN_SIM = 0.78


# écritures courantes -> une forme unique (clés et valeurs sans espaces ni accents)
ALIAS = {"manchesterunited": "manunited", "manchesterutd": "manunited", "manutd": "manunited",
         "manchestercity": "mancity", "wolverhampton": "wolves", "wolverhamptonwanderers": "wolves",
         "nottinghamforest": "nottmforest", "nottmforest": "nottmforest", "spurs": "tottenham",
         "tottenhamhotspur": "tottenham", "newcastleunited": "newcastle", "newcastleutd": "newcastle",
         "atleticomadrid": "athmadrid", "atlmadrid": "athmadrid", "athleticbilbao": "athbilbao",
         "athleticclub": "athbilbao", "atbilbao": "athbilbao", "sportingcp": "sportinglisbon",
         "sporting": "sportinglisbon", "sportingclube": "sportinglisbon", "borussiadortmund": "dortmund",
         "bayernmunich": "bayernmunchen", "bayern": "bayernmunchen", "inter": "intermilan",
         "internazionale": "intermilan", "psg": "parissg", "parissaintgermain": "parissg",
         "leicestercity": "leicester", "westhamunited": "westham", "brightonhovealbion": "brighton",
         "sheffieldwednesday": "sheffwed", "sheffieldwed": "sheffwed", "sheffieldunited": "sheffutd"}


def _norm(s):
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"\b(fc|cf|sc|ac|as|afc|cd|ud)\b", " ", s)
    s = re.sub(r"[^a-z0-9]", "", s)
    return ALIAS.get(s, s)


def name_sim(a, b):
    x, y = _norm(a), _norm(b)
    if not x or not y:
        return 0.0
    if x == y:
        return 1.0
    if min(len(x), len(y)) >= 4 and (x in y or y in x):
        return 0.9
    return difflib.SequenceMatcher(None, x, y).ratio()


def read_external(data):
    """CSV externe (octets/texte) -> tableau normalisé avec colonnes date, league, home, away, source, score."""
    if isinstance(data, bytes):
        data = data.decode("utf-8-sig", errors="replace")
    import io
    df = pd.read_csv(io.StringIO(data))
    df.columns = [str(c).strip().lower() for c in df.columns]
    need = ["date", "home", "away", "source", "score"]
    miss = [c for c in need if c not in df.columns]
    if miss:
        raise ValueError("colonnes manquantes : " + ", ".join(miss))
    if "league" not in df.columns:
        df["league"] = ""
    df["date"] = pd.to_datetime(df["date"], errors="coerce").dt.strftime("%Y-%m-%d")
    df["source"] = df["source"].map(lambda s: SRC_ALIASES.get(_norm(s), ""))
    df["score"] = df["score"].map(sc.clean_score)
    df["league"] = df["league"].fillna("").astype(str).str.strip()
    return df.dropna(subset=["date"])[["date", "league", "home", "away", "source", "score"]].reset_index(drop=True)


def merge_external(store, ext):
    """Remplit les colonnes de source du suivi. Retourne (suivi, rapport) ; rapport = liste de dicts."""
    store = sc.normalize(store)
    rows = store.to_dict("records")
    report = []
    for e in ext.to_dict("records"):
        if not e["source"]:
            report.append({**e, "état": "source inconnue"})
            continue
        if not e["score"]:
            report.append({**e, "état": "score illisible"})
            continue
        d = pd.Timestamp(e["date"])
        best, bi = 0.0, None
        for i, r in enumerate(rows):
            if abs((pd.Timestamp(r["date"]) - d).days) > 1:
                continue
            if e["league"] and r["league"] and e["league"] != r["league"]:
                continue
            s = min(name_sim(e["home"], r["home"]), name_sim(e["away"], r["away"]))
            if s > best:
                best, bi = s, i
        if bi is not None and best >= MIN_SIM:
            rows[bi][e["source"]] = e["score"]
            report.append({**e, "état": "rapproché avec " + rows[bi]["home"] + " - " + rows[bi]["away"]})
        else:
            new = {c: "" for c in sc.COLS}
            new.update({"date": e["date"], "league": e["league"], "home": e["home"], "away": e["away"],
                        e["source"]: e["score"]})
            for c in ("p1", "pn", "p2", "hg", "ag"):
                new[c] = float("nan")
            rows.append(new)
            report.append({**e, "état": "nouveau match (non trouvé dans le suivi)"})
    out = sc.normalize(pd.DataFrame(rows, columns=sc.COLS)) if rows else store
    return out, report
