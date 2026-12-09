"""Test : les xG améliorent-ils les marchés de buts (plus/moins de 2,5, les deux équipes marquent, score exact) ?

Même méthode que le test xG du 1/N/2 : on rejoue le passé, le modèle ne voit jamais le match qu'il prédit.
A = modèle actuel (buts), B = même modèle appris sur les xG, C = moyenne des matrices de scores de A et B.
Pour le plus/moins de 2,5 buts on compare aussi à la cote de clôture (marge retirée par la méthode de Shin).
Il n'existe pas de cote de référence gratuite pour « les deux équipes marquent » ni pour le score exact :
on y mesure seulement si le modèle s'améliore.
"""
import numpy as np
import pandas as pd

import tune_core as tc
import xg_core as xc
from dixon_coles import probs_1x2  # noqa: F401  (gardé pour cohérence des imports)

OU_PRIORITY = [                           # cotes de clôture d'abord, puis avant-match
    ("PC>2.5", "PC<2.5"), ("AvgC>2.5", "AvgC<2.5"), ("B365C>2.5", "B365C<2.5"),
    ("P>2.5", "P<2.5"), ("Avg>2.5", "Avg<2.5"), ("B365>2.5", "B365<2.5"),
]
G = 8
I, J = np.meshgrid(np.arange(G + 1), np.arange(G + 1), indexing="ij")
OVER = (I + J) >= 3
BTTS = (I >= 1) & (J >= 1)


def load_ou(code, n_seasons, cache="data"):
    """Matchs joués + cotes plus/moins de 2,5 buts (ou1 = plus, ou2 = moins)."""
    frames = []
    for k, season in enumerate(tc.season_codes(n_seasons)):
        raw = tc._load_csv(code, season, cache, refresh=(k == 0))
        if raw is None or not {"Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG"}.issubset(raw.columns):
            continue
        d = pd.DataFrame({
            "Date": pd.to_datetime(raw["Date"], dayfirst=True, errors="coerce"),
            "HomeTeam": raw["HomeTeam"], "AwayTeam": raw["AwayTeam"],
            "FTHG": pd.to_numeric(raw["FTHG"], errors="coerce"),
            "FTAG": pd.to_numeric(raw["FTAG"], errors="coerce")})
        o1 = pd.Series(np.nan, index=raw.index)
        o2 = o1.copy()
        for c1, c2 in OU_PRIORITY:
            if not (c1 in raw.columns and c2 in raw.columns):
                continue
            pair = raw[[c1, c2]].apply(pd.to_numeric, errors="coerce")
            ok = pair.notna().all(axis=1) & (pair > 1.0).all(axis=1) & o1.isna()
            o1[ok], o2[ok] = pair.loc[ok, c1], pair.loc[ok, c2]
        d["ou1"], d["ou2"] = o1, o2
        frames.append(d.dropna(subset=["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG"]))
    if not frames:
        raise RuntimeError("Aucune donnée trouvée pour ce championnat.")
    out = pd.concat(frames, ignore_index=True).drop_duplicates(["Date", "HomeTeam", "AwayTeam"])
    out["FTHG"], out["FTAG"] = out["FTHG"].astype(int), out["FTAG"].astype(int)
    return out.sort_values("Date").reset_index(drop=True)


def _ll(p, y):
    p = min(max(p, 1e-9), 1 - 1e-9)
    return -np.log(p if y else 1 - p)


def _stats(M, hg, ag):
    over = float(M[OVER].sum())
    btts = float(M[BTTS].sum())
    ex = float(M[hg, ag]) if hg <= G and ag <= G else 1e-6
    return over, btts, ex


def oos_goals(full, test_frac=0.6, block_days=60, min_train=500, progress=None):
    """Une ligne par match prédit : pertes de A, B, C (+ marché pour plus/moins 2,5) sur 3 marchés de buts."""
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
        mB = xc.XGModel(*tc.DEFAULT).fit(train, ref_date=a)
        for t in test.itertuples():
            if t.HomeTeam not in mA.idx or t.AwayTeam not in mA.idx:
                continue
            if t.HomeTeam not in mB.idx or t.AwayTeam not in mB.idx:
                continue
            MA = mA.score_matrix(t.HomeTeam, t.AwayTeam, max_goals=G)
            MB = mB.score_matrix(t.HomeTeam, t.AwayTeam, max_goals=G)
            MC = (MA + MB) / 2
            yo = int(t.FTHG + t.FTAG >= 3)
            yb = int(t.FTHG >= 1 and t.FTAG >= 1)
            rec = {"Date": t.Date, "block": a, "yo": yo}
            for nm, M in (("A", MA), ("B", MB), ("C", MC)):
                o, bt, ex = _stats(M, t.FTHG, t.FTAG)
                rec[f"{nm}_ou"], rec[f"{nm}_bt"], rec[f"{nm}_ex"] = _ll(o, yo), _ll(bt, yb), -np.log(max(ex, 1e-9))
                rec[f"p{nm}"] = o
            rec["M_ou"] = rec["MC_ou"] = rec["pM"] = np.nan
            q = np.array([t.ou1, t.ou2], float)
            if np.all(np.isfinite(q)) and np.all(q > 1.0):
                pm = float(tc.norm_shin(q)[0])
                rec["pM"] = pm
                rec["M_ou"] = _ll(pm, yo)
                rec["MC_ou"] = _ll(0.75 * pm + 0.25 * rec["pC"], yo)
            rows.append(rec)
    return pd.DataFrame(rows)


def run_league(code, years, n_seasons, fetch=xc.fetch_csv, load=load_ou, progress=None, min_train=500):
    full = load(code, n_seasons)
    xg = xc.load_xg(code, years, fetch=fetch)
    merged = xc.attach_xg(full, xg)
    ok = merged["XGH"].notna()
    res = oos_goals(merged[ok].reset_index(drop=True), min_train=min_train, progress=progress)
    res.attrs["matched"] = int(ok.sum())
    res.attrs["candidates"] = int(full["Date"].between(xg["Date"].min(), xg["Date"].max()).sum())
    res.attrs["missing"] = list(xg.attrs.get("missing", []))
    return res


def summary(R):
    def z(df, a, b):
        return tc.paired_z((df[a] - df[b]).to_numpy())

    out = {"n": len(R)}
    for mk in ("ou", "bt", "ex"):
        for nm in "ABC":
            out[f"{nm}_{mk}"] = float(R[f"{nm}_{mk}"].mean())
        out[f"z_BA_{mk}"] = z(R, f"B_{mk}", f"A_{mk}")
        out[f"z_CA_{mk}"] = z(R, f"C_{mk}", f"A_{mk}")
    both = R.dropna(subset=["M_ou"])
    out["n_market"] = len(both)
    for nm in ("A", "C", "M", "MC"):
        out[f"{nm}_m"] = float(both[f"{nm}_ou"].mean()) if len(both) else np.nan
    out["z_AM"] = z(both, "A_ou", "M_ou") if len(both) else np.nan
    out["z_CM"] = z(both, "C_ou", "M_ou") if len(both) else np.nan
    out["z_MCM"] = z(both, "MC_ou", "M_ou") if len(both) else np.nan
    out["cal_A"], out["cal_B"] = float(R["pA"].mean()), float(R["pB"].mean())
    out["cal_M"] = float(both["pM"].mean()) if len(both) else np.nan
    out["cal_real"] = float(R["yo"].mean())
    return out
