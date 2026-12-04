import numpy as np
import pandas as pd
import streamlit as st

import pro_core as pc
import tune_core as tc
from dixon_coles import LEAGUES

st.set_page_config(page_title="Vérif données", page_icon="🧪", layout="wide")
st.title("🧪 Vérification des données du modèle pro")
st.caption(
    "Le moteur est identique dans « Modèle pro » et « Réglage moteur », pourtant le même modèle "
    "affiche 1,0347 d'un côté et 1,0148 de l'autre. Cette page cherche pourquoi : elle fait tourner "
    "le même moteur propre sur les données de chaque page et compare. Elle ne modifie rien."
)


@st.cache_data(ttl=43200, show_spinner=False)
def pro_build(code):
    return pc.build(code)


@st.cache_data(ttl=43200, show_spinner=False)
def clean_full(code):
    return tc.load_full(code, n_seasons=5)


def clean_run(df, label, bar, lo, hi):
    g = tc.oos_grid(df, [tc.DEFAULT], progress=lambda f: bar.progress(lo + (hi - lo) * min(f, 1.0)))
    return {"Source": label, "Matchs en base": len(df),
            "Du": df["Date"].min().strftime("%d/%m/%Y"), "Au": df["Date"].max().strftime("%d/%m/%Y"),
            "Matchs testés": len(g), "log-loss": float(g[tc.DEFAULT].mean())}


code = st.selectbox("Championnat", list(LEAGUES), index=list(LEAGUES).index("E0"), key="vd_code")
if st.button("Lancer la vérification", type="primary", use_container_width=True, key="vd_go"):
    st.session_state["vd_run"] = code
run = st.session_state.get("vd_run")
if not run:
    st.info("Choisis un championnat puis touche « Lancer la vérification » (3 à 6 minutes la première fois).")
    st.stop()

try:
    bar = st.progress(0.0, text="Préparation...")
    with st.spinner("Chargement des données et du modèle pro..."):
        res = pro_build(run)
        full = clean_full(run)
    info, df_pro = res["info"], res["df"]
    missing = [c for c in ("Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG") if c not in df_pro.columns]
    if missing:
        st.error(f"Les données du modèle pro n'ont pas les colonnes attendues : {missing}. "
                 f"Colonnes présentes : {list(df_pro.columns)}")
        st.stop()
    a = clean_run(full, "Réglage moteur (données propres)", bar, 0.0, 0.5)
    b = clean_run(df_pro, "Données du modèle pro, moteur propre", bar, 0.5, 1.0)
    bar.empty()
except Exception as exc:
    st.error(f"Vérification impossible ({exc}).")
    st.stop()

c = {"Source": "Chiffre affiché par Modèle pro (buts seuls)", "Matchs en base": len(df_pro),
     "Du": df_pro["Date"].min().strftime("%d/%m/%Y"), "Au": df_pro["Date"].max().strftime("%d/%m/%Y"),
     "Matchs testés": int(info["n"]), "log-loss": float(info["ll_goals"])}
t = pd.DataFrame([a, b, c])
t["log-loss"] = t["log-loss"].map(lambda v: f"{v:.4f}")
st.subheader(f"{LEAGUES[run]}")
st.dataframe(t, hide_index=True, use_container_width=True)

A, B, C = a["log-loss"], b["log-loss"], c["log-loss"]
if abs(B - A) < 0.004 and C - B > 0.008:
    st.error(
        f"Les données sont les mêmes ({A:.4f} et {B:.4f} avec le moteur propre), mais « Modèle pro » "
        f"affiche {C:.4f}. Le calcul de test de « Modèle pro » est donc moins bon que le calcul propre : "
        "ses chiffres (1,0347 pour l'actuel, 1,0092 pour le pro) ne sont pas comparables à ceux du marché "
        "et il faut corriger son test.")
elif B - A > 0.008:
    st.warning(
        f"Les données du modèle pro donnent {B:.4f} avec le moteur propre, contre {A:.4f} avec les données "
        "de « Réglage moteur » : la différence vient des données (période, saisons ou matchs retirés). "
        "Regarde les colonnes « Du », « Au » et « Matchs en base ».")
else:
    st.success("Pas d'écart important entre les trois chiffres : la différence observée venait d'ailleurs.")
st.caption("Log-loss : plus petit = meilleur. Le marché (cotes de clôture) fait environ 0,997 sur ces matchs.")
