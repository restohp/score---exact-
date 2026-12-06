import numpy as np
import pandas as pd
import streamlit as st

import conditions_core as cn
import tune_core as tc
from dixon_coles import LEAGUES, probs_1x2

st.set_page_config(page_title="Diagnostic 0-0", page_icon="🩺", layout="wide")
st.title("🩺 Diagnostic : probabilités anormalement hautes")
st.caption(
    "Dans l'analyse des conditions, quand le modèle annonce un 0-0 il lui donne en moyenne environ 40 % "
    "de chances, alors qu'il tombe autour de 12 % du temps. Cette page cherche d'où ça vient : équipes "
    "avec peu de matchs récents, ou autre cause. Elle rejoue le passé sans jamais montrer au modèle le "
    "match qu'il prédit."
)


@st.cache_data(ttl=86400, show_spinner=False)
def diag_for(code, test_frac=0.4, block_days=60, min_train=600):
    df = tc.load_full(code, n_seasons=5)
    d = df.sort_values("Date").reset_index(drop=True)
    start = max(min_train, int(len(d) * (1 - test_frac)))
    t0, tend = d["Date"].iloc[start], d["Date"].max()
    edges = list(pd.date_range(t0, tend + pd.Timedelta(days=block_days), freq=f"{block_days}D"))
    rows = []
    for a, b in zip(edges[:-1], edges[1:]):
        test = d[(d["Date"] >= a) & (d["Date"] < b)]
        if test.empty:
            continue
        train = d[d["Date"] < a]
        m = tc.DixonColesTuned(*tc.DEFAULT).fit(train, ref_date=a)
        recent = train[train["Date"] >= a - pd.Timedelta(days=365)]
        cnt = pd.concat([recent["HomeTeam"], recent["AwayTeam"]]).value_counts()
        for t in test.itertuples():
            if t.HomeTeam not in m.idx or t.AwayTeam not in m.idx:
                continue
            M = m.score_matrix(t.HomeTeam, t.AwayTeam)
            p = probs_1x2(M)
            pick = int(np.argmax(p))
            ii, jj = np.indices(M.shape)
            mask = (ii > jj) if pick == 0 else ((ii == jj) if pick == 1 else (ii < jj))
            ci, cj = np.unravel_index(np.argmax(np.where(mask, M, -1.0)), M.shape)
            real = (int(t.FTHG), int(t.FTAG))
            rows.append({
                "Championnat": code, "Date": t.Date, "Domicile": t.HomeTeam, "Exterieur": t.AwayTeam,
                "pred": f"{ci}-{cj}", "reel": f"{real[0]}-{real[1]}",
                "p_cons": float(M[ci, cj]), "hit_cons": int((ci, cj) == real),
                "n_dom": int(cnt.get(t.HomeTeam, 0)), "n_ext": int(cnt.get(t.AwayTeam, 0)),
                "buts_prevus": float((M * (ii + jj)).sum()),
            })
    return pd.DataFrame(rows)


defaults = [c for c in ("E0", "D1", "SP1", "I1", "F1") if c in LEAGUES]
codes = st.multiselect("Championnats", list(LEAGUES), default=defaults,
                       format_func=lambda c: f"{LEAGUES[c]} ({c})", key="dz_codes")
if st.button("Lancer le diagnostic", type="primary", use_container_width=True, key="dz_go"):
    st.session_state["dz_run"] = list(codes)
run = st.session_state.get("dz_run")
if not run:
    st.info("Choisis des championnats puis touche « Lancer le diagnostic » (environ 1 minute par "
            "championnat la première fois, instantané ensuite). Les 5 grands suffisent pour commencer.")
    st.stop()

parts, bar = [], st.progress(0.0, text="Rejeu du passé...")
for i, code in enumerate(run):
    try:
        parts.append(diag_for(code))
    except Exception as exc:
        st.warning(f"{LEAGUES[code]} : ignoré ({exc}).")
    bar.progress((i + 1) / len(run))
bar.empty()
parts = [p for p in parts if not p.empty]
if not parts:
    st.error("Aucune donnée exploitable.")
    st.stop()
R = pd.concat(parts, ignore_index=True)
R["hist_min"] = np.minimum(R["n_dom"], R["n_ext"])
st.success(f"{len(R)} matchs rejoués, {len(parts)} championnat(s).")

# ------------------------------------------------------------------ A. le 0-0
st.subheader("A. Quand le modèle annonce 0-0")
Z = R[R["pred"] == "0-0"]
if Z.empty:
    st.info("Le modèle n'a jamais annoncé 0-0 sur ces matchs.")
else:
    a1, a2, a3 = st.columns(3)
    a1.metric("Fois annoncé", len(Z))
    a2.metric("Probabilité donnée (moyenne)", f"{Z['p_cons'].mean():.1%}")
    a3.metric("Réellement tombé", f"{Z['hit_cons'].mean():.1%}")
    st.caption(f"Probabilité donnée : médiane {Z['p_cons'].median():.1%}, maximum {Z['p_cons'].max():.1%}. "
               "Si la médiane est normale (10 à 20 %) et la moyenne énorme, quelques cas extrêmes "
               "tirent tout vers le haut.")
    ex = Z.sort_values("p_cons", ascending=False).head(25)[
        ["Date", "Championnat", "Domicile", "Exterieur", "p_cons", "buts_prevus", "reel", "n_dom", "n_ext"]].copy()
    ex["Date"] = pd.to_datetime(ex["Date"]).dt.strftime("%d/%m/%Y")
    ex["p_cons"] = ex["p_cons"].map(lambda v: f"{v:.0%}")
    ex["buts_prevus"] = ex["buts_prevus"].map(lambda v: f"{v:.2f}")
    ex.columns = ["Date", "Champ.", "Domicile", "Extérieur", "Proba du 0-0", "Buts prévus au total",
                  "Score réel", "Matchs dom. (1 an)", "Matchs ext. (1 an)"]
    st.markdown("**Les 25 cas où la probabilité du 0-0 est la plus haute**")
    st.dataframe(ex, hide_index=True, use_container_width=True)

# ------------------------------------------------------------------ B. seuil
st.subheader("B. Tous les scores annoncés avec une probabilité très haute")
thr = st.slider("Probabilité du score annoncé à partir de (%)", 20, 50, 25, key="dz_thr") / 100
A = R[R["p_cons"] >= thr]
if A.empty:
    st.info("Aucun match au-dessus de ce seuil.")
else:
    b1, b2, b3 = st.columns(3)
    b1.metric("Matchs concernés", len(A))
    b2.metric("Probabilité donnée (moyenne)", f"{A['p_cons'].mean():.1%}")
    b3.metric("Réellement tombés", f"{A['hit_cons'].mean():.1%}")
    A = A.assign(Historique=np.where(A["hist_min"] < 30, "une équipe avec peu de matchs (< 30 sur 1 an)",
                                     "historique normal"))
    g = A.groupby("Historique").agg(Matchs=("hit_cons", "size"), Annoncé=("p_cons", "mean"),
                                    Réel=("hit_cons", "mean"), Buts_prévus=("buts_prevus", "mean")).reset_index()
    g["Annoncé"] = g["Annoncé"].map(lambda v: f"{v:.1%}")
    g["Réel"] = g["Réel"].map(lambda v: f"{v:.1%}")
    g["Buts_prévus"] = g["Buts_prévus"].map(lambda v: f"{v:.2f}")
    g = g.rename(columns={"Buts_prévus": "Buts prévus (moyenne)"})
    st.dataframe(g, hide_index=True, use_container_width=True)
    low = A[A["hist_min"] < 30]
    share = len(low) / len(A)
    if share >= 0.6:
        st.warning(f"{share:.0%} de ces cas impliquent une équipe avec peu de matchs récents : le modèle "
                   "manque de données et devient trop sûr de lui. Piste : plafonner la confiance, ou "
                   "écarter ces matchs, quand une équipe a moins de 30 matchs sur l'année.")
    elif share >= 0.3:
        st.info(f"{share:.0%} de ces cas impliquent une équipe avec peu de matchs récents : c'est une "
                "cause partielle, pas la seule.")
    else:
        st.info(f"Seulement {share:.0%} de ces cas viennent d'équipes avec peu de matchs : la cause est "
                "ailleurs. Regarde les « buts prévus » : si ce sont des matchs où le modèle attend très "
                "peu de buts, il surestime peut-être les matchs fermés.")

# ------------------------------------------------------------------ C. calibration
st.subheader("C. La probabilité annoncée est-elle honnête, du plus bas au plus haut ?")
edges = [0, 0.10, 0.12, 0.14, 0.18, 0.25, 0.35, 1.01]
labels = ["< 10 %", "10 à 12 %", "12 à 14 %", "14 à 18 %", "18 à 25 %", "25 à 35 %", "35 % et plus"]
R["Tranche"] = pd.cut(R["p_cons"], edges, labels=labels, right=False)
rows = []
for lab, S in R.groupby("Tranche", observed=True):
    n = len(S)
    k = int(S["hit_cons"].sum())
    lo, hi = cn.wilson(k, n)
    rows.append({"Probabilité annoncée": str(lab), "Matchs": n, "Annoncé (moyenne)": f"{S['p_cons'].mean():.1%}",
                 "Réel": f"{k / n:.1%}", "Fourchette réelle": f"{lo:.1%} à {hi:.1%}",
                 "Écart (pt)": f"{(k / n - S['p_cons'].mean()) * 100:+.1f}"})
st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
st.caption("Un modèle honnête a « Réel » proche de « Annoncé » partout. Un écart très négatif dans les "
           "tranches hautes signifie que les probabilités élevées sont gonflées : à ne pas croire telles "
           "quelles. Les tranches de moins de 30 matchs sont peu fiables.")
st.caption("Ces résultats décrivent le passé et ne garantissent rien.")
