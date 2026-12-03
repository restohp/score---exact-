"""Suivi des pronostics de scores : Forebet, Soccer-Vista, Score Analyse, BetScore et modèle pro.

Tout tient dans un tableau (une ligne par match). Le tableau se sauvegarde en CSV.
Aucune source n'est « crue » : on compare ce qu'elle avait annoncé à ce qui s'est passé.
"""
import io
import math
import re

import numpy as np
import pandas as pd

SOURCES = {"model": "Modèle pro", "forebet": "Forebet", "soccervista": "Soccer-Vista",
           "scoreanalyse": "Score Analyse", "betscore": "BetScore"}
EXTERNAL = [k for k in SOURCES if k != "model"]
COLS = ["date", "league", "home", "away", "model", "forebet", "soccervista", "scoreanalyse",
        "betscore", "p1", "pn", "p2", "hg", "ag"]
KEY = ["date", "home", "away"]

_RE_SCORE = re.compile(r"^\s*(\d{1,2})\s*[-:–—]\s*(\d{1,2})\s*$")


def parse_score(x):
    """'2-1' / '2:1' / '2 – 1' -> (2, 1) ; sinon None."""
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return None
    m = _RE_SCORE.match(str(x))
    return (int(m.group(1)), int(m.group(2))) if m else None


def clean_score(x):
    p = parse_score(x)
    return f"{p[0]}-{p[1]}" if p else ""


def outcome(h, a):
    return 0 if h > a else (1 if h == a else 2)


def empty_store():
    return pd.DataFrame({c: pd.Series(dtype="object") for c in COLS}).astype(
        {"p1": float, "pn": float, "p2": float, "hg": float, "ag": float})


def normalize(df):
    """Remet un tableau (venant d'un CSV ou de la page) au format standard."""
    df = df.copy()
    for c in COLS:
        if c not in df.columns:
            df[c] = np.nan if c in ("p1", "pn", "p2", "hg", "ag") else ""
    df = df[COLS]
    df["date"] = pd.to_datetime(df["date"], errors="coerce").dt.strftime("%Y-%m-%d")
    df = df.dropna(subset=["date"])
    for c in ("league", "home", "away"):
        df[c] = df[c].fillna("").astype(str).str.strip()
    for c in ["model"] + EXTERNAL:
        df[c] = df[c].apply(clean_score)
    for c in ("p1", "pn", "p2", "hg", "ag"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df[(df["home"] != "") & (df["away"] != "")]
    return df.reset_index(drop=True)


def from_csv(data):
    """CSV (bytes ou texte) -> tableau standard."""
    if isinstance(data, bytes):
        data = data.decode("utf-8-sig", errors="replace")
    return normalize(pd.read_csv(io.StringIO(data)))


def to_csv(df):
    return df.to_csv(index=False).encode("utf-8")


def add_rows(store, new):
    """Ajoute des matchs. Si le match existe déjà, on complète les cases vides sans rien effacer."""
    store, new = normalize(store), normalize(new)
    if new.empty:
        return store, 0, 0
    added = updated = 0
    idx = {tuple(r): i for i, r in enumerate(store[KEY].itertuples(index=False, name=None))}
    rows = store.to_dict("records")
    for r in new.to_dict("records"):
        k = (r["date"], r["home"], r["away"])
        if k in idx:
            cur = rows[idx[k]]
            changed = False
            for c in ["model"] + EXTERNAL + ["league"]:
                if r[c] and cur[c] != r[c] and (c != "model" or not cur[c]):
                    cur[c] = r[c]
                    changed = True
            for c in ("p1", "pn", "p2"):
                if pd.isna(cur[c]) and not pd.isna(r[c]):
                    cur[c] = r[c]
                    changed = True
            updated += int(changed)
        else:
            idx[k] = len(rows)
            rows.append(r)
            added += 1
    return normalize(pd.DataFrame(rows, columns=COLS)), added, updated


def update_results(store, results, today=None):
    """Remplit hg/ag des matchs joués. results : Date, HomeTeam, AwayTeam, FTHG, FTAG."""
    store = normalize(store)
    today = pd.Timestamp(today or pd.Timestamp.today()).normalize()
    r = results.dropna(subset=["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG"]).copy()
    r["Date"] = pd.to_datetime(r["Date"]).dt.normalize()
    by = {}
    for t in r.itertuples(index=False):
        by.setdefault((t.HomeTeam, t.AwayTeam), []).append((t.Date, int(t.FTHG), int(t.FTAG)))
    filled = 0
    for i, row in store.iterrows():
        if not pd.isna(row["hg"]):
            continue
        d = pd.Timestamp(row["date"])
        if d > today:
            continue
        cands = [c for c in by.get((row["home"], row["away"]), []) if abs((c[0] - d).days) <= 2]
        if cands:
            best = min(cands, key=lambda c: abs((c[0] - d).days))
            store.at[i, "hg"], store.at[i, "ag"] = best[1], best[2]
            filled += 1
    return store, filled


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (c - h, c + h)


def _metrics(sub, key):
    """Qualité d'une source sur les matchs joués où elle a donné un score."""
    pr = sub[key].apply(parse_score)
    ok = pr.notna()
    sub, pr = sub[ok], pr[ok]
    n = len(sub)
    if n == 0:
        return None
    ph = np.array([p[0] for p in pr])
    pa = np.array([p[1] for p in pr])
    hg, ag = sub["hg"].to_numpy(), sub["ag"].to_numpy()
    exact = int(((ph == hg) & (pa == ag)).sum())
    res = int((np.sign(ph - pa) == np.sign(hg - ag)).sum())
    o25 = int(((ph + pa >= 3) == (hg + ag >= 3)).sum())
    gg = int((((ph > 0) & (pa > 0)) == ((hg > 0) & (ag > 0))).sum())
    lo, hi = wilson(res, n)
    return {"n": n, "exact": exact, "res": res, "o25": o25, "gg": gg,
            "err": float(np.abs((ph + pa) - (hg + ag)).mean()), "res_lo": lo, "res_hi": hi}


def report(store):
    """(tableau par source, tableau modèle contre chaque source sur les mêmes matchs)."""
    store = normalize(store)
    played = store.dropna(subset=["hg", "ag"])
    rows = []
    for k, label in SOURCES.items():
        m = _metrics(played, k)
        if m is None:
            continue
        rows.append({"Source": label, "Matchs": m["n"],
                     "Score exact": m["exact"] / m["n"],
                     "1/N/2 juste": m["res"] / m["n"],
                     "Fourchette 1/N/2": f"{m['res_lo']:.0%} à {m['res_hi']:.0%}",
                     "+2,5 juste": m["o25"] / m["n"], "GG/NG juste": m["gg"] / m["n"],
                     "Erreur moy. buts": m["err"]})
    main = pd.DataFrame(rows)
    h2h = []
    for k in EXTERNAL:
        common = played[played["model"].apply(parse_score).notna() & played[k].apply(parse_score).notna()]
        if common.empty:
            continue
        mm, ms = _metrics(common, "model"), _metrics(common, k)
        both = lone_m = lone_s = 0
        for t in common.itertuples():
            pm, ps = parse_score(t.model), parse_score(getattr(t, k))
            real = outcome(int(t.hg), int(t.ag))
            a, b = outcome(*pm) == real, outcome(*ps) == real
            both += a and b
            lone_m += a and not b
            lone_s += b and not a
        h2h.append({"Source": SOURCES[k], "Matchs communs": len(common),
                    "Modèle 1/N/2": mm["res"] / mm["n"], "Source 1/N/2": ms["res"] / ms["n"],
                    "Modèle seul juste": lone_m, "Source seule juste": lone_s,
                    "Modèle score exact": mm["exact"] / mm["n"],
                    "Source score exact": ms["exact"] / ms["n"]})
    return main, pd.DataFrame(h2h)
