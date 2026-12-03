"""Réglage du moteur Dixon-Coles et comparaison honnête au marché.

1. Réglage : on teste plusieurs valeurs de « oubli des vieux matchs » (xi) et de « régularisation »
   (ridge) sur des matchs jamais vus. Le choix se fait sur la 1re moitié de la période de test ;
   il est CONFIRMÉ sur la 2e moitié, que le choix n'a jamais vue (sinon le résultat serait trop beau).
2. Marché : on utilise les cotes de CLÔTURE quand elles existent, avec trois façons de retirer la
   marge du bookmaker (proportionnelle, puissance, Shin). On voit ainsi l'écart réel au marché.
Rien ici ne modifie ta page « Modèle pro » : c'est un banc d'essai.
"""
import numpy as np
import pandas as pd
from scipy.optimize import brentq, minimize

from dixon_coles import LEAGUES, DixonColes, _load_csv, probs_1x2, season_codes

DEFAULT = (0.0018, 0.001)                 # réglage actuel de l'appli
XIS = (0.0007, 0.0012, 0.0018, 0.0030, 0.0050)
RIDGES = (0.001, 0.01, 0.05, 0.2)

ODDS_PRIORITY = [                         # cotes de clôture d'abord, puis avant-match
    ("PSCH", "PSCD", "PSCA", "clôture Pinnacle"),
    ("AvgCH", "AvgCD", "AvgCA", "clôture moyenne"),
    ("B365CH", "B365CD", "B365CA", "clôture Bet365"),
    ("AvgH", "AvgD", "AvgA", "avant-match moyenne"),
    ("B365H", "B365D", "B365A", "avant-match Bet365"),
]


# ----------------------------------------------------------------------
# Modèle avec régularisation réglable et gradient exact (rapide)
# ----------------------------------------------------------------------
class DixonColesTuned(DixonColes):
    def __init__(self, xi=0.0018, ridge=0.001):
        super().__init__(xi=xi)
        self.ridge = float(ridge)

    def fit(self, df, ref_date=None):
        data = df.dropna(subset=["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG"]).copy()
        if len(data) < 50:
            raise ValueError("Moins de 50 matchs : historique insuffisant.")
        ref_date = pd.Timestamp(ref_date if ref_date is not None else data["Date"].max())
        teams = sorted(set(data["HomeTeam"]) | set(data["AwayTeam"]))
        index = {t: i for i, t in enumerate(teams)}
        n = len(teams)
        hi = data["HomeTeam"].map(index).to_numpy()
        ai = data["AwayTeam"].map(index).to_numpy()
        hg = data["FTHG"].astype(int).to_numpy().astype(float)
        ag = data["FTAG"].astype(int).to_numpy().astype(float)
        days = (ref_date - data["Date"]).dt.days.clip(lower=0).to_numpy()
        w = np.exp(-self.xi * days)
        m00 = (hg == 0) & (ag == 0)
        m01 = (hg == 0) & (ag == 1)
        m10 = (hg == 1) & (ag == 0)
        m11 = (hg == 1) & (ag == 1)
        ridge = self.ridge

        def unpack(p):
            return (p[:n] - p[:n].mean(), p[n:2 * n] - p[n:2 * n].mean(),
                    p[2 * n], p[2 * n + 1], p[2 * n + 2])

        def fg(p):
            att, de, ha, rho, mu = unpack(p)
            eh = mu + att[hi] + de[ai] + ha
            ea = mu + att[ai] + de[hi]
            ehc, eac = np.clip(eh, -5, 4), np.clip(ea, -5, 4)
            lh, la = np.exp(ehc), np.exp(eac)
            tau = np.ones(len(data))
            tau[m00] = 1 - lh[m00] * la[m00] * rho
            tau[m01] = 1 + lh[m01] * rho
            tau[m10] = 1 + la[m10] * rho
            tau[m11] = 1 - rho
            tau = np.clip(tau, 1e-8, None)
            ll = np.log(tau) + hg * ehc - lh + ag * eac - la
            f = -float(np.sum(w * ll)) + ridge * float(np.square(p[:2 * n]).sum())
            gh, ga = hg - lh, ag - la
            d_rho = np.zeros(len(data))
            gh[m00] += -lh[m00] * la[m00] * rho / tau[m00]
            ga[m00] += -lh[m00] * la[m00] * rho / tau[m00]
            d_rho[m00] = -lh[m00] * la[m00] / tau[m00]
            gh[m01] += lh[m01] * rho / tau[m01]
            d_rho[m01] = lh[m01] / tau[m01]
            ga[m10] += la[m10] * rho / tau[m10]
            d_rho[m10] = la[m10] / tau[m10]
            d_rho[m11] = -1.0 / tau[m11]
            gh = gh * ((eh > -5) & (eh < 4))
            ga = ga * ((ea > -5) & (ea < 4))
            wgh, wga = w * gh, w * ga
            g_att = np.bincount(hi, wgh, n) + np.bincount(ai, wga, n)
            g_def = np.bincount(ai, wgh, n) + np.bincount(hi, wga, n)
            g = np.zeros(2 * n + 3)
            g[:n] = -(g_att - g_att.mean()) + 2 * ridge * p[:n]
            g[n:2 * n] = -(g_def - g_def.mean()) + 2 * ridge * p[n:2 * n]
            g[2 * n] = -wgh.sum()
            g[2 * n + 1] = -float(np.sum(w * d_rho))
            g[2 * n + 2] = -(wgh.sum() + wga.sum())
            return f, g

        self._fg = fg
        init = np.zeros(2 * n + 3)
        init[2 * n], init[2 * n + 1], init[2 * n + 2] = 0.2, -0.05, 0.25
        bounds = [(None, None)] * (2 * n + 1) + [(-0.25, 0.25)] + [(None, None)]
        res = minimize(fg, init, jac=True, method="L-BFGS-B", bounds=bounds,
                       options={"maxiter": 500})
        if not np.isfinite(res.fun):
            raise RuntimeError(f"Échec du modèle : {res.message}")
        self.teams, self.idx = teams, index
        self.att, self.defense, self.home, self.rho, self.mu = unpack(res.x)
        self.optimization_message = str(res.message)
        return self


# ----------------------------------------------------------------------
# Données avec cotes
# ----------------------------------------------------------------------
def load_full(code, n_seasons=5, cache="data"):
    """Matchs joués + meilleures cotes disponibles (clôture si possible)."""
    frames = []
    for k, season in enumerate(season_codes(n_seasons)):
        raw = _load_csv(code, season, cache, refresh=(k == 0))
        if raw is None or not {"Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG"}.issubset(raw.columns):
            continue
        d = pd.DataFrame({
            "Date": pd.to_datetime(raw["Date"], dayfirst=True, errors="coerce"),
            "HomeTeam": raw["HomeTeam"], "AwayTeam": raw["AwayTeam"],
            "FTHG": pd.to_numeric(raw["FTHG"], errors="coerce"),
            "FTAG": pd.to_numeric(raw["FTAG"], errors="coerce")})
        o1 = pd.Series(np.nan, index=raw.index)
        oX, o2 = o1.copy(), o1.copy()
        src = pd.Series("", index=raw.index, dtype=object)
        for c1, cx, c2, label in ODDS_PRIORITY:
            if not all(c in raw.columns for c in (c1, cx, c2)):
                continue
            tri = raw[[c1, cx, c2]].apply(pd.to_numeric, errors="coerce")
            ok = tri.notna().all(axis=1) & (tri > 1.0).all(axis=1) & o1.isna()
            o1[ok], oX[ok], o2[ok] = tri.loc[ok, c1], tri.loc[ok, cx], tri.loc[ok, c2]
            src[ok] = label
        d["o1"], d["oX"], d["o2"], d["odds_src"] = o1, oX, o2, src
        frames.append(d.dropna(subset=["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG"]))
    if not frames:
        raise RuntimeError("Aucune donnée trouvée pour ce championnat.")
    out = pd.concat(frames, ignore_index=True).drop_duplicates(["Date", "HomeTeam", "AwayTeam"])
    out["FTHG"], out["FTAG"] = out["FTHG"].astype(int), out["FTAG"].astype(int)
    return out.sort_values("Date").reset_index(drop=True)


# ----------------------------------------------------------------------
# Retrait de la marge du bookmaker
# ----------------------------------------------------------------------
def norm_proportional(o):
    q = 1.0 / np.asarray(o, float)
    return q / q.sum()


def norm_power(o):
    pi = 1.0 / np.asarray(o, float)
    if pi.sum() <= 1.0 + 1e-12:
        return pi / pi.sum()
    f = lambda k: (pi ** k).sum() - 1.0
    hi = 10.0
    while f(hi) > 0 and hi < 400:
        hi *= 2
    if f(hi) > 0:
        return pi / pi.sum()
    k = brentq(f, 1.0, hi)
    q = pi ** k
    return q / q.sum()


def norm_shin(o):
    pi = 1.0 / np.asarray(o, float)
    s = pi.sum()
    if s <= 1.0 + 1e-12:
        return pi / s

    def q(z):
        return (np.sqrt(z * z + 4 * (1 - z) * pi * pi / s) - z) / (2 * (1 - z))

    f = lambda z: q(z).sum() - 1.0
    if f(0.0) <= 0 or f(0.6) >= 0:
        return pi / s
    z = brentq(f, 0.0, 0.6)
    p = q(z)
    return p / p.sum()


NORMS = {"proportionnelle": norm_proportional, "puissance": norm_power, "Shin": norm_shin}


# ----------------------------------------------------------------------
# Test hors échantillon pour toute une grille de réglages
# ----------------------------------------------------------------------
def configs():
    return [(xi, r) for xi in XIS for r in RIDGES]


def oos_grid(df, cfgs=None, test_frac=0.4, block_days=60, min_train=600, progress=None):
    """Prédit chaque match de la période de test avec des modèles entraînés avant lui.
    Renvoie un tableau : une ligne par match, une colonne de log-loss par réglage."""
    cfgs = list(cfgs or configs())
    d = df.sort_values("Date").reset_index(drop=True)
    start = max(min_train, int(len(d) * (1 - test_frac)))
    if start >= len(d) - 30:
        raise ValueError("Pas assez de matchs pour un test fiable.")
    t0, tend = d["Date"].iloc[start], d["Date"].max()
    edges = list(pd.date_range(t0, tend + pd.Timedelta(days=block_days), freq=f"{block_days}D"))
    rows, skipped = [], 0
    total = max(1, (len(edges) - 1) * len(cfgs))
    done = 0
    for a, b in zip(edges[:-1], edges[1:]):
        test = d[(d["Date"] >= a) & (d["Date"] < b)]
        if test.empty:
            done += len(cfgs)
            continue
        train = d[d["Date"] < a]
        models = {}
        for cfg in cfgs:
            models[cfg] = DixonColesTuned(*cfg).fit(train, ref_date=a)
            done += 1
            if progress:
                progress(done / total)
        known = set(models[cfgs[0]].idx)
        for t in test.itertuples():
            if t.HomeTeam not in known or t.AwayTeam not in known:
                skipped += 1
                continue
            y = 0 if t.FTHG > t.FTAG else (1 if t.FTHG == t.FTAG else 2)
            rec = {"Date": t.Date, "HomeTeam": t.HomeTeam, "AwayTeam": t.AwayTeam, "y": y,
                   "block": a}
            for cfg in cfgs:
                p = probs_1x2(models[cfg].score_matrix(t.HomeTeam, t.AwayTeam))
                rec[cfg] = -float(np.log(max(p[y], 1e-12)))
            rows.append(rec)
    out = pd.DataFrame(rows)
    out.attrs["skipped"] = skipped
    return out


def paired_z(diff):
    """z de la différence moyenne (négatif = le 1er est meilleur)."""
    diff = np.asarray(diff, float)
    n = len(diff)
    if n < 20:
        return float("nan")
    se = diff.std(ddof=1) / np.sqrt(n)
    return float(diff.mean() / se) if se > 0 else 0.0


def tune_report(grid, cfgs=None):
    """Choix sur la 1re moitié, confirmation sur la 2e. Renvoie un dict de résultats."""
    cfgs = list(cfgs or configs())
    g = grid.sort_values("Date").reset_index(drop=True)
    half = len(g) // 2
    tune, conf = g.iloc[:half], g.iloc[half:]
    scores = pd.DataFrame({
        "xi": [c[0] for c in cfgs], "ridge": [c[1] for c in cfgs],
        "log-loss (choix)": [float(tune[c].mean()) for c in cfgs],
        "log-loss (confirmation)": [float(conf[c].mean()) for c in cfgs]})
    best = min(cfgs, key=lambda c: tune[c].mean())
    dflt = DEFAULT if DEFAULT in cfgs else cfgs[0]
    diff_conf = (conf[best] - conf[dflt]).to_numpy()
    by_block = (g[best] - g[dflt]).groupby(g["block"]).mean()
    return {"scores": scores, "best": best, "default": dflt, "n_tune": len(tune), "n_conf": len(conf),
            "gain_conf": float(diff_conf.mean()), "z_conf": paired_z(diff_conf),
            "blocks_better": int((by_block < 0).sum()), "blocks": int(len(by_block)),
            "skipped": int(grid.attrs.get("skipped", 0))}


def market_report(grid, full, best, dflt):
    """Modèle (réglage actuel et meilleur) contre le marché, sur les mêmes matchs."""
    m = grid.merge(full[["Date", "HomeTeam", "AwayTeam", "o1", "oX", "o2", "odds_src"]],
                   on=["Date", "HomeTeam", "AwayTeam"], how="left").dropna(subset=["o1", "oX", "o2"])
    if len(m) < 50:
        return None
    odds = m[["o1", "oX", "o2"]].to_numpy(float)
    y = m["y"].to_numpy(int)
    out = {"n": len(m), "src": m["odds_src"].value_counts().to_dict(), "rows": []}
    for name, fn in NORMS.items():
        q = np.array([fn(o) for o in odds])
        ll_m = -np.log(np.clip(q[np.arange(len(y)), y], 1e-12, None))
        for label, cfg in (("modèle actuel", dflt), ("modèle réglé", best)):
            ll_g = m[cfg].to_numpy(float)
            out["rows"].append({"Marge retirée": name, "Modèle": label, "log-loss modèle": float(ll_g.mean()),
                                "log-loss marché": float(ll_m.mean()),
                                "Écart": float(ll_g.mean() - ll_m.mean()),
                                "z (négatif = modèle meilleur)": paired_z(ll_g - ll_m)})
    return out
