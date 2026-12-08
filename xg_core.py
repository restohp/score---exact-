"""Test : les xG (buts attendus) améliorent-ils les prévisions, et battent-ils le marché ?

Données xG : archive gratuite xGTables.io (xG d'Understat, 5 grands championnats, 2017/18 à 2025/26).
On rejoue le passé (le modèle ne voit jamais le match qu'il prédit) avec :
  A = modèle actuel (buts), B = même modèle appris sur les xG, C = moyenne de A et B,
et on compare à la cote de clôture du marché (marge retirée par la méthode de Shin).
"""
import difflib
import re
import unicodedata

import numpy as np
import pandas as pd
import requests
from scipy.optimize import minimize

import tune_core as tc
from dixon_coles import probs_1x2

SLUGS = {"E0": "epl", "SP1": "la-liga", "I1": "serie-a", "D1": "bundesliga", "F1": "ligue-1"}
URL = "https://www.xgtables.io/history/{slug}/{year}/fixtures.csv"
HEADERS = {"User-Agent": "Mozilla/5.0 (analyse personnelle, 1 requete par saison)"}

_ALIAS = {"manchesterunited": "manunited", "manchestercity": "mancity", "wolverhamptonwanderers": "wolves",
          "nottinghamforest": "nottmforest", "tottenhamhotspur": "tottenham", "newcastleunited": "newcastle",
          "atleticomadrid": "athmadrid", "athleticbilbao": "athbilbao", "athleticclub": "athbilbao",
          "borussiadortmund": "dortmund", "bayernmunich": "bayernmunchen", "internazionale": "intermilan",
          "parissaintgermain": "parissg", "psg": "parissg", "westhamunited": "westham",
          "leicestercity": "leicester", "brightonhovealbion": "brighton", "sheffieldunited": "sheffutd",
          "borussiamgladbach": "mgladbach", "borussiamonchengladbach": "mgladbach",
          "rbleipzig": "leipzig", "bayerleverkusen": "leverkusen", "eintrachtfrankfurt": "eintrachtfrankfurt",
          "realbetis": "betis", "celtavigo": "celta", "rayovallecano": "vallecano"}


def _n(s):
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"\b(fc|cf|sc|ac|as|afc|cd|ud|ssc|us|rc|fsv|vfl|vfb|sv|tsg|bsc)\b", " ", s)
    s = re.sub(r"[^a-z0-9]", "", s)
    return _ALIAS.get(s, s)


def name_sim(a, b):
    x, y = _n(a), _n(b)
    if not x or not y:
        return 0.0
    if x == y:
        return 1.0
    if min(len(x), len(y)) >= 4 and (x in y or y in x):
        return 0.9
    return difflib.SequenceMatcher(None, x, y).ratio()


def _score(txt):
    m = re.search(r"(\d+)\D+(\d+)", str(txt))
    return (int(m.group(1)), int(m.group(2))) if m else None


def fetch_csv(url):
    r = requests.get(url, headers=HEADERS, timeout=40)
    r.raise_for_status()
    from io import StringIO
    return pd.read_csv(StringIO(r.text))


def load_xg(code, years, fetch=fetch_csv):
    """Tableau (Date, home, away, hg, ag, xgh, xga) pour les saisons demandées ; saisons absentes ignorées."""
    frames, missing = [], []
    for y in years:
        try:
            d = fetch(URL.format(slug=SLUGS[code], year=y))
        except Exception:
            missing.append(y)
            continue
        need = {"date", "home", "away", "score", "home_xg", "away_xg"}
        if not need.issubset(d.columns):
            missing.append(y)
            continue
        sc_ = d["score"].map(_score)
        out = pd.DataFrame({
            "Date": pd.to_datetime(d["date"], errors="coerce").dt.normalize(),
            "xhome": d["home"].astype(str), "xaway": d["away"].astype(str),
            "xhg": sc_.map(lambda t: t[0] if t else np.nan), "xag": sc_.map(lambda t: t[1] if t else np.nan),
            "xgh": pd.to_numeric(d["home_xg"], errors="coerce"),
            "xga": pd.to_numeric(d["away_xg"], errors="coerce")})
        frames.append(out.dropna())
    if not frames:
        raise RuntimeError("Aucune saison xG téléchargée (site inaccessible ou format changé).")
    res = pd.concat(frames, ignore_index=True)
    res.attrs["missing"] = missing
    return res


def attach_xg(full, xg, min_sim=0.35):
    """Ajoute xgh / xga aux matchs de football-data : même jour (±1), même score, noms proches."""
    by_day = {}
    for i, r in enumerate(xg.itertuples(index=False)):
        by_day.setdefault(r.Date, []).append(i)
    xl = list(xg.itertuples(index=False))
    xgh, xga, used = [], [], set()
    for t in full.itertuples(index=False):
        d0 = pd.Timestamp(t.Date).normalize()
        best, bi = -1.0, None
        for dd in (0, -1, 1):
            for i in by_day.get(d0 + pd.Timedelta(days=dd), []):
                if i in used:
                    continue
                x = xl[i]
                if (int(x.xhg), int(x.xag)) != (int(t.FTHG), int(t.FTAG)):
                    continue
                s = min(name_sim(t.HomeTeam, x.xhome), name_sim(t.AwayTeam, x.xaway)) - 0.05 * abs(dd)
                if s > best:
                    best, bi = s, i
        if bi is not None and best >= min_sim:
            used.add(bi)
            xgh.append(float(xl[bi].xgh))
            xga.append(float(xl[bi].xga))
        else:
            xgh.append(np.nan)
            xga.append(np.nan)
    out = full.copy()
    out["XGH"], out["XGA"] = xgh, xga
    return out


class XGModel(tc.DixonColesTuned):
    """Même modèle, appris sur les xG (valeurs décimales) ; pas de correction des petits scores."""

    def fit(self, df, ref_date=None):
        data = df.dropna(subset=["Date", "HomeTeam", "AwayTeam", "XGH", "XGA"]).copy()
        if len(data) < 50:
            raise ValueError("Moins de 50 matchs : historique insuffisant.")
        ref_date = pd.Timestamp(ref_date if ref_date is not None else data["Date"].max())
        teams = sorted(set(data["HomeTeam"]) | set(data["AwayTeam"]))
        index = {t: i for i, t in enumerate(teams)}
        n = len(teams)
        hi = data["HomeTeam"].map(index).to_numpy()
        ai = data["AwayTeam"].map(index).to_numpy()
        hg = data["XGH"].to_numpy(float)
        ag = data["XGA"].to_numpy(float)
        days = (ref_date - data["Date"]).dt.days.clip(lower=0).to_numpy()
        w = np.exp(-self.xi * days)
        ridge = self.ridge

        def unpack(p):
            return (p[:n] - p[:n].mean(), p[n:2 * n] - p[n:2 * n].mean(), p[2 * n], 0.0, p[2 * n + 1])

        def fg(p):
            att, de, ha, _, mu = unpack(p)
            eh = mu + att[hi] + de[ai] + ha
            ea = mu + att[ai] + de[hi]
            ehc, eac = np.clip(eh, -5, 4), np.clip(ea, -5, 4)
            lh, la = np.exp(ehc), np.exp(eac)
            ll = hg * ehc - lh + ag * eac - la
            f = -float(np.sum(w * ll)) + ridge * float(np.square(p[:2 * n]).sum())
            gh = (hg - lh) * ((eh > -5) & (eh < 4))
            ga = (ag - la) * ((ea > -5) & (ea < 4))
            wgh, wga = w * gh, w * ga
            g_att = np.bincount(hi, wgh, n) + np.bincount(ai, wga, n)
            g_def = np.bincount(ai, wgh, n) + np.bincount(hi, wga, n)
            g = np.zeros(2 * n + 2)
            g[:n] = -(g_att - g_att.mean()) + 2 * ridge * p[:n]
            g[n:2 * n] = -(g_def - g_def.mean()) + 2 * ridge * p[n:2 * n]
            g[2 * n] = -wgh.sum()
            g[2 * n + 1] = -(wgh.sum() + wga.sum())
            return f, g

        init = np.zeros(2 * n + 2)
        init[2 * n], init[2 * n + 1] = 0.2, 0.25
        res = minimize(fg, init, jac=True, method="L-BFGS-B", options={"maxiter": 500})
        if not np.isfinite(res.fun):
            raise RuntimeError(f"Échec du modèle xG : {res.message}")
        self.teams, self.idx = teams, index
        self.att, self.defense, self.home, self.rho, self.mu = unpack(res.x)
        return self


def _shin(o):
    return tc.norm_shin(o)


def oos_xg(full, test_frac=0.6, block_days=60, min_train=500, progress=None):
    """Une ligne par match prédit : pertes (log-loss) de A, B, C, du marché M et de M+C."""
    d = full.dropna(subset=["XGH", "XGA"]).sort_values("Date").reset_index(drop=True)
    start = max(min_train, int(len(d) * (1 - test_frac)))
    if start >= len(d) - 50:
        raise ValueError("Pas assez de matchs avec xG pour un test fiable.")
    t0, tend = d["Date"].iloc[start], d["Date"].max()
    edges = list(pd.date_range(t0, tend + pd.Timedelta(days=block_days), freq=f"{block_days}D"))
    rows = []
    for k, (a, b) in enumerate(zip(edges[:-1], edges[1:])):
        test = d[(d["Date"] >= a) & (d["Date"] < b)]
        if progress:
            progress((k + 1) / max(1, len(edges) - 1))
        if test.empty:
            continue
        train = d[d["Date"] < a]
        mA = tc.DixonColesTuned(*tc.DEFAULT).fit(train, ref_date=a)
        mB = XGModel(*tc.DEFAULT).fit(train, ref_date=a)
        for t in test.itertuples():
            if t.HomeTeam not in mA.idx or t.AwayTeam not in mA.idx:
                continue
            if t.HomeTeam not in mB.idx or t.AwayTeam not in mB.idx:
                continue
            y = 0 if t.FTHG > t.FTAG else (1 if t.FTHG == t.FTAG else 2)
            pA = probs_1x2(mA.score_matrix(t.HomeTeam, t.AwayTeam))
            pB = probs_1x2(mB.score_matrix(t.HomeTeam, t.AwayTeam))
            pC = (pA + pB) / 2
            rec = {"Date": t.Date, "y": y, "block": a,
                   "A": -np.log(max(pA[y], 1e-12)), "B": -np.log(max(pB[y], 1e-12)),
                   "C": -np.log(max(pC[y], 1e-12)), "M": np.nan, "MC": np.nan}
            o = np.array([t.o1, t.oX, t.o2], float)
            if np.all(np.isfinite(o)) and np.all(o > 1.0):
                pM = _shin(o)
                rec["M"] = -np.log(max(pM[y], 1e-12))
                pMC = 0.75 * pM + 0.25 * pC
                rec["MC"] = -np.log(max(pMC[y], 1e-12))
            rows.append(rec)
    return pd.DataFrame(rows)


def run_league(code, years, n_seasons, fetch=fetch_csv, load_full=tc.load_full, progress=None, min_train=500):
    full = load_full(code, n_seasons=n_seasons)
    xg = load_xg(code, years, fetch=fetch)
    merged = attach_xg(full, xg)
    ok = merged["XGH"].notna()
    res = oos_xg(merged[ok].reset_index(drop=True), min_train=min_train, progress=progress)
    res.attrs["matched"] = int(ok.sum())
    res.attrs["candidates"] = int(full["Date"].between(xg["Date"].min(), xg["Date"].max()).sum())
    res.attrs["missing"] = xg.attrs.get("missing", [])
    return res


def summary(R):
    """Pertes moyennes et z appariés (négatif = le premier est meilleur)."""
    def z(a, b):
        return tc.paired_z((R[a] - R[b]).to_numpy())
    both = R.dropna(subset=["M"])
    zz = lambda a, b: tc.paired_z((both[a] - both[b]).to_numpy())
    return {"n": len(R), "n_market": len(both),
            "A": float(R["A"].mean()), "B": float(R["B"].mean()), "C": float(R["C"].mean()),
            "z_BA": z("B", "A"), "z_CA": z("C", "A"),
            "A_m": float(both["A"].mean()) if len(both) else np.nan,
            "C_m": float(both["C"].mean()) if len(both) else np.nan,
            "M": float(both["M"].mean()) if len(both) else np.nan,
            "MC": float(both["MC"].mean()) if len(both) else np.nan,
            "z_AM": zz("A", "M") if len(both) else np.nan, "z_CM": zz("C", "M") if len(both) else np.nan,
            "z_MCM": zz("MC", "M") if len(both) else np.nan}
