"""Conditions dans lesquelles un score exact annoncé se réalise (+2,5 / -2,5, GG, top 3, confiance...).

Entrée commune : un tableau R avec une ligne par match et les colonnes
  Championnat, pred (ex "2-1"), p_cons (probabilité du score annoncé), hit_cons (0/1),
  p_top3, hit_top3 (0/1), p_fav, p_o25 (proba +2,5), p_gg (proba GG).
"""
import math
import re

import numpy as np
import pandas as pd

T_HIGH, T_MID = 0.14, 0.11

O25_EDGES = [0, 0.40, 0.50, 0.60, 1.0]
O25_LABELS = ["< 40 % (plutôt -2,5)", "40 à 50 %", "50 à 60 %", "≥ 60 % (plutôt +2,5)"]
GG_LABELS = ["< 40 % (plutôt NG)", "40 à 50 %", "50 à 60 %", "≥ 60 % (plutôt GG)"]
FAV_EDGES = [0, 0.40, 0.50, 0.60, 1.0]
FAV_LABELS = ["favori < 40 %", "40 à 50 %", "50 à 60 %", "favori ≥ 60 %"]
CONF_EDGES = [0, T_MID, T_HIGH, 1.0]
CONF_LABELS = [f"faible (< {T_MID:.0%})", f"moyen ({T_MID:.0%} à {T_HIGH:.0%})", f"fort (≥ {T_HIGH:.0%})"]

FEATURES = {"b_o25": "Buts prévus (probabilité de +2,5)",
            "b_gg": "Les deux marquent (probabilité de GG)",
            "b_conf": "Confiance du score annoncé",
            "b_top3": "Poids du top 3 (somme des 3 scores)",
            "b_fav": "Force du favori"}


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


def z_two(k1, n1, k2, n2):
    if n1 == 0 or n2 == 0:
        return 0.0
    pp = (k1 + k2) / (n1 + n2)
    se = math.sqrt(pp * (1 - pp) * (1 / n1 + 1 / n2))
    return (k1 / n1 - k2 / n2) / se if se > 0 else 0.0


def _cut(s, edges, labels):
    e = list(edges)
    e[-1] = e[-1] + 1e-9
    return pd.cut(s, e, labels=labels, right=False, include_lowest=True, ordered=True)


def add_buckets(R):
    R = R.copy()
    R["b_o25"] = _cut(R["p_o25"], O25_EDGES, O25_LABELS)
    R["b_gg"] = _cut(R["p_gg"], O25_EDGES, GG_LABELS)
    R["b_fav"] = _cut(R["p_fav"], FAV_EDGES, FAV_LABELS)
    R["b_conf"] = _cut(R["p_cons"], CONF_EDGES, CONF_LABELS)
    q = np.unique(np.quantile(R["p_top3"], [0, .25, .5, .75, 1]))
    if len(q) >= 3:
        labels = [f"{a:.0%} à {b:.0%}" for a, b in zip(q[:-1], q[1:])]
        R["b_top3"] = _cut(R["p_top3"], q, labels)
    else:
        R["b_top3"] = "tous"
    return R


def table_by(R, col):
    """Taux de score exact et de top 3 par tranche d'une condition."""
    base = R["hit_cons"].mean() if len(R) else float("nan")
    rows = []
    for lab, S in R.groupby(col, observed=True):
        n = len(S)
        if n == 0:
            continue
        k = int(S["hit_cons"].sum())
        lo, hi = wilson(k, n)
        rows.append({"Condition": str(lab), "Matchs": n, "Score exact": k / n,
                     "Fourchette": f"{lo:.1%} à {hi:.1%}", "Gain vs tous (pt)": (k / n - base) * 100,
                     "Vrai score dans le top 3": S["hit_top3"].mean()})
    return pd.DataFrame(rows)


def rank_conditions(R, min_n=100):
    """Chaque tranche contre le reste des matchs : où le score exact tombe-t-il vraiment plus/moins ?"""
    out = []
    tot_k, tot_n = int(R["hit_cons"].sum()), len(R)
    for col, name in FEATURES.items():
        if col not in R.columns:
            continue
        for lab, S in R.groupby(col, observed=True):
            n, k = len(S), int(S["hit_cons"].sum())
            if n < min_n or tot_n - n < min_n:
                continue
            z = z_two(k, n, tot_k - k, tot_n - n)
            out.append({"Critère": name, "Condition": str(lab), "Matchs": n, "Score exact": k / n,
                        "Reste des matchs": (tot_k - k) / (tot_n - n), "z": z})
    return pd.DataFrame(out).sort_values("z", ascending=False).reset_index(drop=True) if out else pd.DataFrame()


def _fmt(k, n, min_n=30):
    return f"{k / n:.1%} (n={n})" if n >= min_n else (f"— (n={n})" if n else "—")


def by_league(R):
    rows = []
    for lg, S in R.groupby("Championnat"):
        def cell(mask):
            T = S[mask]
            return _fmt(int(T["hit_cons"].sum()), len(T))
        rows.append({"Championnat": lg, "Matchs": len(S),
                     "Score exact": f"{S['hit_cons'].mean():.1%}",
                     "Top 3": f"{S['hit_top3'].mean():.1%}",
                     "Match à +2,5 prévu (≥ 50 %)": cell(S["p_o25"] >= 0.5),
                     "Match à -2,5 prévu (< 50 %)": cell(S["p_o25"] < 0.5),
                     "GG prévu (≥ 50 %)": cell(S["p_gg"] >= 0.5),
                     "NG prévu (< 50 %)": cell(S["p_gg"] < 0.5),
                     f"Confiance forte (≥ {T_HIGH:.0%})": cell(S["p_cons"] >= T_HIGH),
                     "Top 3 lourd (≥ 33 %)": cell(S["p_top3"] >= 0.33)})
    return pd.DataFrame(rows).sort_values("Matchs", ascending=False).reset_index(drop=True)


def cross(R):
    """Grille +2,5 prévu x GG prévu : taux de score exact (n)."""
    A = R.assign(o=np.where(R["p_o25"] >= 0.5, "+2,5 prévu", "-2,5 prévu"),
                 g=np.where(R["p_gg"] >= 0.5, "GG prévu", "NG prévu"))
    rows = []
    for o in ("-2,5 prévu", "+2,5 prévu"):
        r = {"": o}
        for g in ("NG prévu", "GG prévu"):
            S = A[(A["o"] == o) & (A["g"] == g)]
            r[g] = _fmt(int(S["hit_cons"].sum()), len(S))
        rows.append(r)
    return pd.DataFrame(rows)


def by_pred(R, top=10, min_n=30):
    rows = []
    for sc, S in R.groupby("pred"):
        if len(S) < min_n:
            continue
        k = int(S["hit_cons"].sum())
        lo, hi = wilson(k, len(S))
        rows.append({"Score annoncé": sc, "Fois annoncé": len(S), "Tombé": k, "Taux": k / len(S),
                     "Fourchette": f"{lo:.1%} à {hi:.1%}", "Probabilité moyenne donnée": S["p_cons"].mean()})
    D = pd.DataFrame(rows)
    return D.sort_values("Fois annoncé", ascending=False).head(top).reset_index(drop=True) if len(D) else D


def _sum_top3(txt):
    nums = re.findall(r"\(([0-9.]+)\)", str(txt))
    return float(sum(float(x) for x in nums)) if nums else float("nan")


def from_daily_csv(frames):
    """CSV exportés par « Liste du jour » -> tableau commun (matchs joués seulement)."""
    D = pd.concat(frames, ignore_index=True)
    need = ["ligue", "p1", "pN", "p2", "score_prevu", "confiance_score", "top3", "p_plus25", "p_gg",
            "buts_dom", "buts_ext", "score_exact", "top3_juste"]
    miss = [c for c in need if c not in D.columns]
    if miss:
        raise ValueError("colonnes manquantes : " + ", ".join(miss))
    key = [c for c in ("date", "domicile", "exterieur") if c in D.columns]
    if key:
        D = D.sort_values(key).drop_duplicates(key, keep="last")
    D = D.dropna(subset=["buts_dom", "buts_ext", "score_exact", "confiance_score"])
    R = pd.DataFrame({
        "Championnat": D["ligue"].astype(str), "pred": D["score_prevu"].astype(str),
        "p_cons": D["confiance_score"].astype(float), "hit_cons": D["score_exact"].astype(int),
        "p_top3": D["top3"].map(_sum_top3), "hit_top3": D["top3_juste"].astype(int),
        "p_fav": D[["p1", "pN", "p2"]].astype(float).max(axis=1),
        "p_o25": D["p_plus25"].astype(float), "p_gg": D["p_gg"].astype(float)})
    return R.dropna(subset=["p_top3"]).reset_index(drop=True)
