import numpy as np
import pandas as pd
import streamlit as st

import tune_core as tc
from dixon_coles import LEAGUES, DixonColes, probs_1x2

st.set_page_config(page_title="Vérif moteur", page_icon="🔍", layout="wide")
st.title("🔍 Vérification du moteur")
st.caption(
    "Question : l'ancien moteur d'ajustement (celui des pages Modèle pro et Auto-correction) "
    "converge-t-il aussi bien que le nouveau (celui de « Réglage moteur ») ? Les deux sont "
    "mathématiquement le même modèle ; seule la méthode de calcul change. S'ils donnent des "
    "résultats différents sur de vrais matchs, l'un des deux calcule mal. Cette page ne modifie rien."
)


@st.cache_data(ttl=43200, show_spinner=False)
def full_data(code):
    return tc.load_full(code, n_seasons=5)


def fit_ok(msg):
    m = str(msg).upper()
    return ("CONVERGENCE" in m) or ("NORM OF PROJECTED GRADIENT" in m) or ("NORM_OF_PROJ" in m)


def compare(df, progress=None, test_frac=0.4, block_days=60, min_train=600):
    d = df.sort_values("Date").reset_index(drop=True)
    start = max(min_train, int(len(d) * (1 - test_frac)))
    t0, tend = d["Date"].iloc[start], d["Date"].max()
    edges = list(pd.date_range(t0, tend + pd.Timedelta(days=block_days), freq=f"{block_days}D"))
    rows, conv_old, conv_new, fits = [], 0, 0, 0
    for k, (a, b) in enumerate(zip(edges[:-1], edges[1:])):
        test = d[(d["Date"] >= a) & (d["Date"] < b)]
        if test.empty:
            continue
        train = d[d["Date"] < a]
        old = DixonColes(0.0018).fit(train, ref_date=a)
        new = tc.DixonColesTuned(0.0018, 0.001).fit(train, ref_date=a)
        fits += 1
        conv_old += fit_ok(old.optimization_message)
        conv_new += fit_ok(new.optimization_message)
        for t in test.itertuples():
            if t.HomeTeam not in old.idx or t.AwayTeam not in old.idx:
                continue
            y = 0 if t.FTHG > t.FTAG else (1 if t.FTHG == t.FTAG else 2)
            po = probs_1x2(old.score_matrix(t.HomeTeam, t.AwayTeam))
            pn = probs_1x2(new.score_matrix(t.HomeTeam, t.AwayTeam))
            rows.append({"Date": t.Date, "HomeTeam": t.HomeTeam, "AwayTeam": t.AwayTeam, "y": y,
                         "ll_old": -np.log(max(po[y], 1e-12)), "ll_new": -np.log(max(pn[y], 1e-12)),
                         "maxdiff": float(np.abs(po - pn).max())})
        if progress:
            progress((k + 1) / max(1, len(edges) - 1))
    return pd.DataFrame(rows), fits, conv_old, conv_new


code = st.selectbox("Championnat", list(LEAGUES), index=list(LEAGUES).index("E0"), key="ver_code")
if st.button("Lancer la vérification", type="primary", use_container_width=True, key="ver_go"):
    st.session_state["ver_run"] = code
run = st.session_state.get("ver_run")
if not run:
    st.info("Choisis un championnat puis touche « Lancer la vérification » (1 à 4 minutes).")
    st.stop()

try:
    with st.spinner("Chargement des matchs..."):
        full = full_data(run)
    bar = st.progress(0.0, text="Comparaison des deux moteurs...")
    res, fits, c_old, c_new = compare(full, progress=lambda f: bar.progress(min(f, 1.0)))
    bar.empty()
except Exception as exc:
    st.error(f"Vérification impossible ({exc}).")
    st.stop()

n = len(res)
d = (res["ll_new"] - res["ll_old"]).to_numpy()
z = 0.0 if abs(d.mean()) < 1e-6 else tc.paired_z(d)
st.subheader(f"{LEAGUES[run]} : {n} matchs testés sur {fits} ré-entraînements")
a, b, c = st.columns(3)
a.metric("Ancien moteur (log-loss)", f"{res['ll_old'].mean():.4f}")
b.metric("Nouveau moteur (log-loss)", f"{res['ll_new'].mean():.4f}")
c.metric("Écart (nouveau - ancien)", f"{d.mean():+.4f}", help="Négatif = le nouveau se trompe moins")
st.markdown(f"**z : {z:+.2f}** · écart maximal entre les deux probabilités sur un match : "
            f"**{res['maxdiff'].max():.3f}** · écart moyen : **{res['maxdiff'].mean():.4f}**")
st.markdown(f"Ré-entraînements où l'optimiseur dit avoir convergé : ancien **{c_old}/{fits}**, "
            f"nouveau **{c_new}/{fits}**.")

if abs(d.mean()) < 0.002 and res["maxdiff"].mean() < 0.01:
    st.success("Les deux moteurs donnent les mêmes résultats : le calcul de l'ancien est correct. "
               "L'écart avec les chiffres de « Modèle pro » vient d'ailleurs (autres matchs ou autres paramètres).")
elif z < -2:
    st.error("Le nouveau moteur se trompe nettement moins que l'ancien : l'ancien calcul converge mal. "
             "Les pages Modèle pro, Auto-correction et Cartes seraient sous-estimées. À corriger.")
elif z > 2:
    st.warning("Le nouveau moteur est nettement moins bon que l'ancien : il y a un défaut dans le nouveau. "
               "Ne l'utilise pas ; je corrige.")
else:
    st.info("Pas de différence assez nette pour trancher sur cette ligue. Essaie une autre ligue.")
st.caption("Pour comparer : « Modèle pro » affichait 1,0347 pour le modèle actuel en Premier League, et "
           "« Réglage moteur » 1,0148 pour le même modèle. Cette page cherche d'où vient cet écart.")
