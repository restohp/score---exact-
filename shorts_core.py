"""Test gratuit : deux améliorations possibles sans abonnement.

1. « Correction du biais » : le modèle actuel (A) sous-estime un peu les buts. On corrige ses taux de buts par un
   facteur appris uniquement sur les prévisions PASSÉES (jamais sur le match prédit) : variante AC.
2. « xG simplifiés » : une estimation des buts attendus à partir des tirs et des tirs cadrés des fichiers
   football-data (gratuits, nombreux championnats). Les coefficients sont appris sur le début de la période
   seulement. Modèle S = même modèle appris sur ces xG simplifiés ; AS = moyenne des matrices de A et de S.
On mesure 4 marchés (1/N/2, plus/moins 2,5, les deux équipes marquent, score exact) et on compare au marché
(cote de clôture, marge retirée) pour le 1/N/2 et le plus/moins 2,5.
"""
import numpy as np
import pandas as pd
from scipy.stats import poisson

import goals_core as gc
import tune_core as tc
import xg_core as xc
from dixon_coles import probs_1x2

G = gc.G


def load_shots(code, n_seasons, cache="data"):
    """Matchs joués + tirs/tirs cadrés + cotes 1/N/2 et plus/moins 2,5."""
    frames = []
    for k, season in enumerate(tc.season_codes(n_seasons)):
        raw = tc._load_csv(code, season, cache, refresh=(k == 0))
        need = {"Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "HS", "AS", "HST", "AST"}
        if raw is None or not need.issubset(raw.columns):
            continue
        d = pd.DataFrame({"Date": pd.to_datetime(raw["Date"], dayfirst=True, errors="coerce"),
                          "HomeTeam": raw["HomeTeam"], "AwayTeam": raw["AwayTeam"]})
        for c in ("FTHG", "FTAG", "HS", "AS", "HST", "AST"):
            d[c] = pd.to_numeric(raw[c], errors="coerce")
        o = {k_: pd.Series(np.nan, index=raw.index) for k_ in ("o1", "oX", "o2", "ou1", "ou2")}
        for c1, cx, c2, _ in tc.ODDS_PRIORITY:
            if not all(c in raw.columns for c in (c1, cx, c2)):
                continue
            tri = raw[[c1, cx, c2]].apply(pd.to_numeric, errors="coerce")
            ok = tri.notna().all(axis=1) & (tri > 1.0).all(axis=1) & o["o1"].isna()
            o["o1"][ok], o["oX"][ok], o["o2"][ok] = tri.loc[ok, c1], tri.loc[ok, cx], tri.loc[ok, c2]
        for c1, c2 in gc.OU_PRIORITY:
            if not (c1 in raw.columns and c2 in raw.columns):
                continue
            pair = raw[[c1, c2]].apply(pd.to_numeric, errors="coerce")
            ok = pair.notna().all(axis=1) & (pair > 1.0).all(axis=1) & o["ou1"].isna()
            o["ou1"][ok], o["ou2"][ok] = pair.loc[ok, c1], pair.loc[ok, c2]
        for k_, v in o.items():
            d[k_] = v
        frames.append(d.dropna(subset=["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "HS", "AS", "HST", "AST"]))
    if not frames:
        raise RuntimeError("Pas de colonnes de tirs pour ce championnat.")
    out = pd.concat(frames, ignore_index=True).drop_duplicates(["Date", "HomeTeam", "AwayTeam"])
    out["FTHG"], out["FTAG"] = out["FTHG"].astype(int), out["FTAG"].astype(int)
    return out.sort_values("Date").reset_index(drop=True)


def fit_proxy(d):
    """Buts ≈ a × tirs cadrés + b × autres tirs (domicile et extérieur regroupés, sans constante)."""
    X = np.vstack([np.column_stack([d["HST"], d["HS"] - d["HST"]]),
                   np.column_stack([d["AST"], d["AS"] - d["AST"]])]).astype(float)
    y = np.concatenate([d["FTHG"], d["FTAG"]]).astype(float)
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    return np.clip(coef, 0.0, None)


def add_proxy(d, coef):
    out = d.copy()
    out["XGH"] = coef[0] * d["HST"] + coef[1] * (d["HS"] - d["HST"])
    out["XGA"] = coef[0] * d["AST"] + coef[1] * (d["AS"] - d["AST"])
    return out


def _matrix(hr, ar, rho):
    goals = np.arange(G + 1)
    m = np.outer(poisson.pmf(goals, hr), poisson.pmf(goals, ar))
    m[0, 0] *= max(1 - hr * ar * rho, 1e-8)
    m[0, 1] *= max(1 + hr * rho, 1e-8)
    m[1, 0] *= max(1 + ar * rho, 1e-8)
    m[1, 1] *= max(1 - rho, 1e-8)
    return m / m.sum()


def _row(M, hg, ag, y1, yo, yb):
    p = probs_1x2(M)
    over, btts, ex = gc._stats(M, hg, ag)
    return {"x2": -np.log(max(p[y1], 1e-12)), "ou": gc._ll(over, yo), "bt": gc._ll(btts, yb),
            "ex": -np.log(max(ex, 1e-9)), "p_over": over, "p": p}


def oos_free(d, test_frac=0.6, block_days=60, min_train=500, progress=None):
    d = d.sort_values("Date").reset_index(drop=True)
    start = max(min_train, int(len(d) * (1 - test_frac)))
    if start >= len(d) - 50:
        raise ValueError("Pas assez de matchs avec tirs pour un test fiable.")
    t0, tend = d["Date"].iloc[start], d["Date"].max()
    coef = fit_proxy(d[d["Date"] < t0])
    d = add_proxy(d, coef)
    edges = list(pd.date_range(t0, tend + pd.Timedelta(days=block_days), freq=f"{block_days}D"))
    rows = []
    pred_sum = act_sum = 0.0            # prévisions passées (hors échantillon) pour la correction du biais
    for k, (a, b) in enumerate(zip(edges[:-1], edges[1:])):
        test = d[(d["Date"] >= a) & (d["Date"] < b)]
        if progress:
            progress((k + 1) / max(1, len(edges) - 1))
        if test.empty:
            continue
        train = d[d["Date"] < a]
        mA = tc.DixonColesTuned(*tc.DEFAULT).fit(train, ref_date=a)
        mS = xc.XGModel(*tc.DEFAULT).fit(train, ref_date=a)
        kfac = act_sum / pred_sum if pred_sum > 0 else 1.0
        blk_pred = blk_act = 0.0
        for t in test.itertuples():
            if t.HomeTeam not in mA.idx or t.AwayTeam not in mA.idx:
                continue
            if t.HomeTeam not in mS.idx or t.AwayTeam not in mS.idx:
                continue
            hr, ar = mA.rates(t.HomeTeam, t.AwayTeam)
            MA = _matrix(hr, ar, mA.rho)
            MAC = _matrix(hr * kfac, ar * kfac, mA.rho)
            MS = mS.score_matrix(t.HomeTeam, t.AwayTeam, max_goals=G)
            MAS = (MA + MS) / 2
            blk_pred += hr + ar
            blk_act += t.FTHG + t.FTAG
            y1 = 0 if t.FTHG > t.FTAG else (1 if t.FTHG == t.FTAG else 2)
            yo = int(t.FTHG + t.FTAG >= 3)
            yb = int(t.FTHG >= 1 and t.FTAG >= 1)
            rec = {"Date": t.Date, "block": a, "yo": yo, "k": kfac}
            pm = np.nan
            for nm, M in (("A", MA), ("AC", MAC), ("S", MS), ("AS", MAS)):
                r = _row(M, t.FTHG, t.FTAG, y1, yo, yb)
                for mk in ("x2", "ou", "bt", "ex"):
                    rec[f"{nm}_{mk}"] = r[mk]
                rec[f"p{nm}"] = r["p_over"]
                if nm == "AS":
                    pAS, pAS_over = r["p"], r["p_over"]
            rec["M_x2"] = rec["MX_x2"] = rec["M_ou"] = rec["MX_ou"] = rec["pM"] = np.nan
            o3 = np.array([t.o1, t.oX, t.o2], float)
            if np.all(np.isfinite(o3)) and np.all(o3 > 1.0):
                pm3 = tc.norm_shin(o3)
                rec["M_x2"] = -np.log(max(pm3[y1], 1e-12))
                rec["MX_x2"] = -np.log(max((0.75 * pm3 + 0.25 * pAS)[y1], 1e-12))
            q = np.array([t.ou1, t.ou2], float)
            if np.all(np.isfinite(q)) and np.all(q > 1.0):
                pm = float(tc.norm_shin(q)[0])
                rec["pM"] = pm
                rec["M_ou"] = gc._ll(pm, yo)
                rec["MX_ou"] = gc._ll(0.75 * pm + 0.25 * pAS_over, yo)
            rows.append(rec)
        pred_sum += blk_pred
        act_sum += blk_act
    res = pd.DataFrame(rows)
    res.attrs["coef"] = [float(coef[0]), float(coef[1])]
    return res


def run_league(code, n_seasons, load=load_shots, progress=None, min_train=500):
    d = load(code, n_seasons)
    res = oos_free(d, min_train=min_train, progress=progress)
    res.attrs["matches"] = int(len(d))
    return res


def summary(R):
    def z(df, a, b):
        return tc.paired_z((df[a] - df[b]).to_numpy())

    out = {"n": len(R)}
    for mk in ("x2", "ou", "bt", "ex"):
        for nm in ("A", "AC", "S", "AS"):
            out[f"{nm}_{mk}"] = float(R[f"{nm}_{mk}"].mean())
        for nm in ("AC", "S", "AS"):
            out[f"z_{nm}_{mk}"] = z(R, f"{nm}_{mk}", f"A_{mk}")
    for mk in ("x2", "ou"):
        both = R.dropna(subset=[f"M_{mk}"])
        out[f"n_{mk}"] = len(both)
        for nm in ("A", "AC", "AS"):
            out[f"{nm}_m_{mk}"] = float(both[f"{nm}_{mk}"].mean()) if len(both) else np.nan
        out[f"M_{mk}"] = float(both[f"M_{mk}"].mean()) if len(both) else np.nan
        out[f"MX_{mk}"] = float(both[f"MX_{mk}"].mean()) if len(both) else np.nan
        out[f"z_MX_{mk}"] = z(both, f"MX_{mk}", f"M_{mk}") if len(both) else np.nan
        out[f"z_AS_M_{mk}"] = z(both, f"AS_{mk}", f"M_{mk}") if len(both) else np.nan
    both = R.dropna(subset=["pM"])
    out["cal_real"] = float(R["yo"].mean())
    out["cal_A"], out["cal_AC"] = float(R["pA"].mean()), float(R["pAC"].mean())
    out["cal_S"] = float(R["pS"].mean())
    out["cal_M"] = float(both["pM"].mean()) if len(both) else np.nan
    return out
