"""Test : les absences de joueurs clés (compositions) apportent-elles une information que la cote de clôture n'a pas ?

Données : archive gratuite xGTables.io (fichiers fixtures + appearances, source Understat).
Pour chaque équipe et chaque match, on compare le onze de départ aux « titulaires habituels » (titulaires d'au moins
la moitié des 10 matchs précédents). On mesure combien de titulaires habituels manquent et combien de production
offensive (xG + xA par 90 min) ils représentaient. Puis on regarde si ces deux nombres corrigent la prévision du
marché sur des matchs jamais vus (rejeu du passé, apprentissage uniquement sur les matchs antérieurs).
"""
from io import StringIO

import numpy as np
import pandas as pd
import requests
from scipy.optimize import minimize

import tune_core as tc
import xg_core as xc

BASE = "https://www.xgtables.io/history/{slug}/{year}/{kind}.csv"
K_PREV = 10        # matchs précédents pour définir les titulaires habituels
MIN_PREV = 5       # il faut au moins 5 matchs précédents
REG = 0.5          # titulaire habituel = titulaire dans au moins 50 % des K derniers matchs


def fetch(url):
    r = requests.get(url, headers=xc.HEADERS, timeout=60)
    r.raise_for_status()
    return pd.read_csv(StringIO(r.text))


def load_lineups(code, years, fetch_fn=fetch):
    """fixtures (fid, Date, home, away, hg, ag) et apparitions (fid, team_id, side, player_id, start, minutes, prod)."""
    fx_l, ap_l, missing = [], [], []
    for y in years:
        try:
            fx = fetch_fn(BASE.format(slug=xc.SLUGS[code], year=y, kind="fixtures"))
            ap = fetch_fn(BASE.format(slug=xc.SLUGS[code], year=y, kind="appearances"))
        except Exception:
            missing.append(y)
            continue
        if not {"fixture_id", "date", "home", "away", "score"}.issubset(fx.columns) or \
                not {"fixture_id", "team_id", "side", "player_id", "position", "minutes", "xg", "xa"}.issubset(ap.columns):
            missing.append(y)
            continue
        sc_ = fx["score"].map(xc._score)
        f = pd.DataFrame({
            "fid": fx["fixture_id"], "Date": pd.to_datetime(fx["date"], errors="coerce").dt.normalize(),
            "xhome": fx["home"].astype(str), "xaway": fx["away"].astype(str),
            "xhg": sc_.map(lambda t: t[0] if t else np.nan), "xag": sc_.map(lambda t: t[1] if t else np.nan)}).dropna()
        a = pd.DataFrame({
            "fid": ap["fixture_id"], "team_id": ap["team_id"], "side": ap["side"].astype(str),
            "player_id": ap["player_id"], "start": (ap["position"].astype(str) != "Sub").astype(int),
            "minutes": pd.to_numeric(ap["minutes"], errors="coerce").fillna(0),
            "prod": pd.to_numeric(ap["xg"], errors="coerce").fillna(0) + pd.to_numeric(ap["xa"], errors="coerce").fillna(0)})
        fx_l.append(f)
        ap_l.append(a)
    if not fx_l:
        raise RuntimeError("Aucun fichier compositions téléchargé (site inaccessible ou format changé).")
    fx_all = pd.concat(fx_l, ignore_index=True).drop_duplicates("fid")
    ap_all = pd.concat(ap_l, ignore_index=True)
    fx_all.attrs["missing"] = missing
    return fx_all, ap_all


def team_features(fx, ap):
    """Une ligne par (fid, side) : n_abs = nb de titulaires habituels absents, att_abs = production (xG+xA/90) perdue."""
    side_of = ap.groupby(["fid", "team_id"])["side"].first().reset_index()
    d = fx.set_index("fid")["Date"]
    side_of["Date"] = side_of["fid"].map(d)
    side_of = side_of.dropna().sort_values(["Date", "fid"])
    starters = {k: set(g.loc[g["start"] == 1, "player_id"]) for k, g in ap.groupby(["fid", "team_id"])}
    stats = {k: g.set_index("player_id")[["minutes", "prod"]] for k, g in ap.groupby(["fid", "team_id"])}
    hist = {}
    out = []
    for r in side_of.itertuples(index=False):
        h = hist.setdefault(r.team_id, [])
        prev = h[-K_PREV:]
        n_abs = att_abs = np.nan
        if len(prev) >= MIN_PREV:
            cnt, mins, prod = {}, {}, {}
            for st, sx in prev:
                for p in st:
                    cnt[p] = cnt.get(p, 0) + 1
                for p, row in sx.iterrows():
                    mins[p] = mins.get(p, 0.0) + row["minutes"]
                    prod[p] = prod.get(p, 0.0) + row["prod"]
            today = starters.get((r.fid, r.team_id), set())
            n_abs = att_abs = 0.0
            for p, c in cnt.items():
                rate = c / len(prev)
                if rate >= REG and p not in today:
                    n_abs += rate
                    att_abs += rate * (90.0 * prod.get(p, 0.0) / max(mins.get(p, 0.0), 1.0))
        out.append({"fid": r.fid, "side": r.side, "n_abs": n_abs, "att_abs": att_abs})
        h.append((starters.get((r.fid, r.team_id), set()), stats.get((r.fid, r.team_id))))
    return pd.DataFrame(out)


def attach_features(full, fx, feats, min_sim=0.35):
    """Rapproche chaque match football-data d'un fid (jour ±1, même score, noms proches) puis ajoute les 4 variables."""
    fl = list(fx.itertuples(index=False))
    by_day = {}
    for i, r in enumerate(fl):
        by_day.setdefault(r.Date, []).append(i)
    fh = feats[feats["side"] == "h"].set_index("fid")
    fa = feats[feats["side"] == "a"].set_index("fid")
    cols = {k: [] for k in ("nH", "nA", "aH", "aA")}
    used = set()
    for t in full.itertuples(index=False):
        d0 = pd.Timestamp(t.Date).normalize()
        best, bi = -1.0, None
        for dd in (0, -1, 1):
            for i in by_day.get(d0 + pd.Timedelta(days=dd), []):
                if i in used:
                    continue
                x = fl[i]
                if (int(x.xhg), int(x.xag)) != (int(t.FTHG), int(t.FTAG)):
                    continue
                s = min(xc.name_sim(t.HomeTeam, x.xhome), xc.name_sim(t.AwayTeam, x.xaway)) - 0.05 * abs(dd)
                if s > best:
                    best, bi = s, i
        v = [np.nan] * 4
        if bi is not None and best >= min_sim:
            used.add(bi)
            fid = fl[bi].fid
            if fid in fh.index and fid in fa.index:
                v = [fh.at[fid, "n_abs"], fa.at[fid, "n_abs"], fh.at[fid, "att_abs"], fa.at[fid, "att_abs"]]
        for k, val in zip(cols, v):
            cols[k].append(val)
    out = full.copy()
    for k in cols:
        out[k] = cols[k]
    return out


def _fit_beta(logpm, X, y, lam=5.0):
    """logits = log(pM) + [bx, 0, -bx] ; y = 0/1/2 (domicile/nul/extérieur). Renvoie b (vecteur)."""
    n, k = X.shape
    s = np.array([1.0, 0.0, -1.0])

    def f(b):
        z = logpm + np.outer(X @ b, s)
        z = z - z.max(axis=1, keepdims=True)
        lse = np.log(np.exp(z).sum(axis=1))
        ll = z[np.arange(n), y] - lse
        return -ll.sum() + lam * float(b @ b)

    return minimize(f, np.zeros(k), method="L-BFGS-B").x


def oos_lineup(df, block_days=60, min_train=400, test_frac=0.6, lam=5.0):
    """Une ligne par match : perte du marché (M) et du marché corrigé par les absences (ML)."""
    d = df.dropna(subset=["nH", "nA", "aH", "aA", "o1", "oX", "o2"]).sort_values("Date").reset_index(drop=True)
    o = d[["o1", "oX", "o2"]].to_numpy(float)
    ok = np.all(np.isfinite(o), axis=1) & np.all(o > 1.0, axis=1)
    d, o = d[ok].reset_index(drop=True), o[ok]
    if len(d) < min_train + 100:
        raise ValueError("Pas assez de matchs avec compositions et cotes.")
    pm = np.vstack([tc.norm_shin(r) for r in o])
    logpm = np.log(np.clip(pm, 1e-9, 1))
    y = np.where(d["FTHG"] > d["FTAG"], 0, np.where(d["FTHG"] == d["FTAG"], 1, 2)).astype(int)
    X = np.column_stack([d["nH"] - d["nA"], d["aH"] - d["aA"]]).astype(float)
    start = max(min_train, int(len(d) * (1 - test_frac)))
    t0, tend = d["Date"].iloc[start], d["Date"].max()
    edges = list(pd.date_range(t0, tend + pd.Timedelta(days=block_days), freq=f"{block_days}D"))
    rows, betas = [], []
    for a, b in zip(edges[:-1], edges[1:]):
        te = np.where((d["Date"] >= a) & (d["Date"] < b))[0]
        tr = np.where(d["Date"] < a)[0]
        if len(te) == 0 or len(tr) < min_train:
            continue
        sd = X[tr].std(axis=0)
        sd[sd == 0] = 1.0
        beta = _fit_beta(logpm[tr], X[tr] / sd, y[tr], lam)
        betas.append(beta)
        z = logpm[te] + np.outer((X[te] / sd) @ beta, np.array([1.0, 0.0, -1.0]))
        z = z - z.max(axis=1, keepdims=True)
        pl = np.exp(z)
        pl /= pl.sum(axis=1, keepdims=True)
        for j, i in enumerate(te):
            rows.append({"Date": d["Date"].iloc[i], "block": a, "M": -np.log(max(pm[i, y[i]], 1e-12)),
                         "ML": -np.log(max(pl[j, y[i]], 1e-12))})
    res = pd.DataFrame(rows)
    res.attrs["beta"] = np.mean(betas, axis=0).tolist() if betas else [float("nan"), float("nan")]
    return res


def run_league(code, years, n_seasons, fetch_fn=fetch, load_full=tc.load_full):
    full = load_full(code, n_seasons=n_seasons)
    fx, ap = load_lineups(code, years, fetch_fn)
    feats = team_features(fx, ap)
    merged = attach_features(full, fx, feats)
    ok = merged["nH"].notna() & merged["nA"].notna()
    res = oos_lineup(merged[ok].reset_index(drop=True))
    res.attrs["matched"] = int(ok.sum())
    res.attrs["candidates"] = int(full["Date"].between(fx["Date"].min(), fx["Date"].max()).sum())
    res.attrs["missing"] = fx.attrs.get("missing", [])
    return res


def summary(R):
    diff = (R["ML"] - R["M"]).to_numpy()
    return {"n": len(R), "M": float(R["M"].mean()), "ML": float(R["ML"].mean()),
            "z": tc.paired_z(diff)}
