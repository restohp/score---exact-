import numpy as np
import pandas as pd
import streamlit as st

import lineup_core as lc
import xg_core as xc
from dixon_coles import LEAGUES

st.set_page_config(page_title="Test compositions", page_icon="🧪", layout="wide")
st.title("🧪 Test : les absences de joueurs clés battent-elles le marché ?")
st.caption(
    "Pour chaque match, on compare le onze de départ aux titulaires habituels de l'équipe (titulaires d'au "
    "moins la moitié des 10 matchs précédents). On compte combien manquent et la production offensive "
    "(xG + xA par 90 min) qu'ils représentaient. Puis on regarde si ces deux nombres corrigent la cote de "
    "clôture sur des matchs jamais vus (le test n'apprend que sur des matchs antérieurs). Source : archive "
    "gratuite xGTables.io (données Understat). Les absences regroupent blessures, suspensions et rotations : "
    "on ne peut pas les séparer avec ces données."
)

N_SEASONS = 8
YEARS = list(range(2019, 2026))
codes_all = [c for c in xc.SLUGS if c in LEAGUES]


@st.cache_data(ttl=86400, show_spinner=False)
def league_res(code):
    return lc.run_league(code, YEARS, N_SEASONS)


codes = st.multiselect("Championnats", codes_all, default=codes_all,
                       format_func=lambda c: f"{LEAGUES[c]} ({c})", key="lu_codes")
st.caption("Environ 3 à 5 minutes par championnat la première fois (résultat gardé 24 h).")
if st.button("Lancer le test", type="primary", use_container_width=True, key="lu_go"):
    st.session_state["lu_run"] = list(codes)
run = st.session_state.get("lu_run")
if not run:
    st.info("Choisis les championnats puis touche « Lancer le test ».")
    st.stop()

parts, notes = [], []
bar = st.progress(0.0, text="Calcul...")
for i, c in enumerate(run):
    bar.progress(i / len(run), text=f"{LEAGUES[c]} ({i + 1}/{len(run)})")
    try:
        R = league_res(c)
        parts.append(R.assign(Championnat=c))
        notes.append((c, R.attrs.get("matched", 0), R.attrs.get("candidates", 0), R.attrs.get("missing", [])))
    except Exception as exc:
        st.warning(f"{LEAGUES[c]} : ignoré ({exc}).")
bar.empty()
if not parts:
    st.error("Aucune donnée exploitable. Les fichiers « appearances » de xgtables.io sont peut-être "
             "inaccessibles depuis l'appli.")
    st.stop()

ALL = pd.concat(parts, ignore_index=True)
for c, matched, cand, missing in notes:
    if cand and matched / cand < 0.8:
        st.warning(f"{LEAGUES[c]} : seulement {matched} matchs sur {cand} utilisables (rapprochement ou "
                   "début de saison sans historique). Résultat moins fiable.")
    if missing:
        st.caption(f"{LEAGUES[c]} : saisons non téléchargées : {', '.join(str(y) for y in missing)}.")

S = lc.summary(ALL)
st.success(f"{S['n']} matchs testés, {len(parts)} championnat(s).")

st.subheader("Le marché corrigé par les absences fait-il mieux que le marché seul ?")
st.caption("Log-loss : plus petit = mieux. z négatif = la version corrigée est meilleure ; -2 ou moins = "
           "différence probablement réelle.")
t = pd.DataFrame([
    {"Prévision": "Marché (cote de clôture)", "Log-loss": f"{S['M']:.4f}", "Écart": "-", "z": "-"},
    {"Prévision": "Marché + absences", "Log-loss": f"{S['ML']:.4f}", "Écart": f"{S['ML'] - S['M']:+.4f}",
     "z": f"{S['z']:+.2f}"}])
st.dataframe(t, hide_index=True, use_container_width=True)

if S["z"] <= -2 and S["ML"] < S["M"]:
    st.success("Les absences apportent une information que la cote de clôture n'avait pas. À confirmer sur "
               "d'autres saisons, et il faudrait que tu aies accès aux compositions avant que les cotes bougent.")
elif S["z"] <= -1:
    st.info("Tendance favorable mais non prouvée. Pas de quoi payer un abonnement.")
else:
    st.warning("Aucun gain : la cote de clôture intègre déjà les absences. Attendu, car les compositions "
               "sortent environ 1 h avant le match et les cotes s'y ajustent.")

rows = []
for c in sorted(ALL["Championnat"].unique()):
    s = lc.summary(ALL[ALL["Championnat"] == c])
    rows.append({"Championnat": LEAGUES[c], "Matchs": s["n"], "Marché": f"{s['M']:.4f}",
                 "Marché + absences": f"{s['ML']:.4f}", "z": f"{s['z']:+.2f}"})
st.markdown("**Par championnat**")
st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
blk = (ALL["ML"] - ALL["M"]).groupby(ALL["block"]).mean()
st.caption(f"Régularité : la version corrigée fait mieux sur {int((blk < 0).sum())} périodes de 60 jours "
           f"sur {len(blk)}.")

st.info(
    "À savoir : (1) ce test donne au marché la meilleure part : la cote de clôture, après annonce des "
    "compositions. Un avantage réel viendrait de parier avant l'annonce, en devinant les absences, ce que ce "
    "test ne mesure pas. (2) La log-loss n'est pas un gain d'argent : après la marge du bookmaker, il faut "
    "un écart bien plus grand. (3) Les absences ne distinguent pas blessure, suspension et rotation. "
    "Ces résultats décrivent le passé et ne garantissent rien.")
