import numpy as np
import pandas as pd
import streamlit as st

import goals_core as gc
import xg_core as xc
from dixon_coles import LEAGUES

st.set_page_config(page_title="Test buts", page_icon="🧪", layout="wide")
st.title("🧪 Test : les xG améliorent-ils les marchés de buts ?")
st.caption(
    "Même méthode que le test xG du 1/N/2 : on rejoue le passé, le modèle ne voit jamais le match qu'il "
    "prédit. A = ton modèle actuel (buts), B = le même appris sur les xG, C = leur moyenne. Trois marchés : "
    "plus/moins de 2,5 buts (comparé à la cote de clôture), les deux équipes marquent et le score exact "
    "(pas de cote de référence gratuite : on mesure seulement si le modèle s'améliore). Source des xG : "
    "archive gratuite xGTables.io (données Understat)."
)

N_SEASONS = 8
YEARS = list(range(2019, 2026))
codes_all = [c for c in xc.SLUGS if c in LEAGUES]


@st.cache_data(ttl=86400, show_spinner=False)
def league_res(code):
    return gc.run_league(code, YEARS, N_SEASONS)


codes = st.multiselect("Championnats", codes_all, default=codes_all,
                       format_func=lambda c: f"{LEAGUES[c]} ({c})", key="gl_codes")
st.caption("Environ 3 à 5 minutes par championnat la première fois (résultat gardé 24 h).")
if st.button("Lancer le test", type="primary", use_container_width=True, key="gl_go"):
    st.session_state["gl_run"] = list(codes)
run = st.session_state.get("gl_run")
if not run:
    st.info("Choisis les championnats puis touche « Lancer le test ».")
    st.stop()

parts, notes = [], []
bar = st.progress(0.0, text="Rejeu du passé...")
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
    st.error("Aucune donnée exploitable. Le site xgtables.io est peut-être inaccessible depuis l'appli.")
    st.stop()

ALL = pd.concat(parts, ignore_index=True)
for c, matched, cand, missing in notes:
    if cand and matched / cand < 0.9:
        st.warning(f"{LEAGUES[c]} : seulement {matched} matchs sur {cand} rapprochés des xG. Résultat moins fiable.")
    if missing:
        st.caption(f"{LEAGUES[c]} : saisons xG non téléchargées : {', '.join(str(y) for y in missing)}.")

S = gc.summary(ALL)
st.success(f"{S['n']} matchs prédits (rejeu du passé), {len(parts)} championnat(s).")

st.subheader("1. Les xG battent-ils les buts, marché par marché ?")
st.caption("Perte moyenne : plus petit = mieux. z négatif = meilleur que A sur les mêmes matchs ; -2 ou "
           "moins = différence probablement réelle. Repères : plus/moins et deux équipes marquent autour de "
           "0,67 à 0,69 ; score exact autour de 3,0 à 3,2.")
rows = []
for mk, name in (("ou", "Plus/moins 2,5 buts"), ("bt", "Les deux équipes marquent"), ("ex", "Score exact")):
    rows.append({"Marché": name, "A : buts": f"{S[f'A_{mk}']:.4f}", "B : xG": f"{S[f'B_{mk}']:.4f}",
                 "C : moyenne": f"{S[f'C_{mk}']:.4f}", "z B vs A": f"{S[f'z_BA_{mk}']:+.2f}",
                 "z C vs A": f"{S[f'z_CA_{mk}']:+.2f}"})
st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
best = min(S[f"z_CA_{m}"] for m in ("ou", "bt", "ex"))
nsig = sum(S[f"z_CA_{m}"] <= -2 for m in ("ou", "bt", "ex"))
if nsig == 3:
    st.success("Les xG améliorent nettement les trois marchés de buts.")
elif nsig >= 1:
    st.info(f"Les xG améliorent {nsig} marché(s) sur 3 de façon nette (z ≤ -2). Regarde le tableau.")
else:
    st.warning("Aucun marché de buts n'est nettement amélioré par les xG.")

rows = []
for c in sorted(ALL["Championnat"].unique()):
    s = gc.summary(ALL[ALL["Championnat"] == c])
    rows.append({"Championnat": LEAGUES[c], "Matchs": s["n"],
                 "z C vs A (plus/moins)": f"{s['z_CA_ou']:+.2f}",
                 "z C vs A (2 équipes)": f"{s['z_CA_bt']:+.2f}",
                 "z C vs A (score exact)": f"{s['z_CA_ex']:+.2f}"})
st.markdown("**Par championnat**")
st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
blk = (ALL["C_ex"] - ALL["A_ex"]).groupby(ALL["block"]).mean()
st.caption(f"Régularité (score exact) : C fait mieux que A sur {int((blk < 0).sum())} périodes de 60 jours "
           f"sur {len(blk)}.")

st.subheader("2. Et face au marché (plus/moins de 2,5 buts) ?")
if S["n_market"] < 100 or not np.isfinite(S["M_m"]):
    st.info("Pas assez de matchs avec cotes plus/moins de 2,5 buts pour comparer au marché.")
else:
    st.caption(f"{S['n_market']} matchs avec cotes de clôture (marge retirée par la méthode de Shin). "
               "« Marché + C » = 75 % marché et 25 % modèle C.")
    t2 = pd.DataFrame([
        {"Prévision": "Marché", "Perte": f"{S['M_m']:.4f}", "Écart vs marché": "-", "z": "-"},
        {"Prévision": "A : buts (actuel)", "Perte": f"{S['A_m']:.4f}", "Écart vs marché": f"{S['A_m'] - S['M_m']:+.4f}",
         "z": f"{S['z_AM']:+.2f}"},
        {"Prévision": "C : buts + xG", "Perte": f"{S['C_m']:.4f}", "Écart vs marché": f"{S['C_m'] - S['M_m']:+.4f}",
         "z": f"{S['z_CM']:+.2f}"},
        {"Prévision": "Marché + C", "Perte": f"{S['MC_m']:.4f}", "Écart vs marché": f"{S['MC_m'] - S['M_m']:+.4f}",
         "z": f"{S['z_MCM']:+.2f}"}])
    st.dataframe(t2, hide_index=True, use_container_width=True)
    if S["C_m"] < S["M_m"] and S["z_CM"] <= -2:
        st.success("Le modèle C fait mieux que le marché sur le plus/moins de 2,5 buts. À confirmer sur "
                   "d'autres saisons et en suivi réel avant d'y croire.")
    else:
        st.warning(f"Le modèle C ne bat pas le marché sur le plus/moins de 2,5 buts (écart de "
                   f"{S['C_m'] - S['M_m']:+.4f}).")
    if S["z_MCM"] <= -2:
        st.info("Mélanger un peu de modèle au marché l'améliore : le modèle apporte une information que le "
                "marché n'a pas déjà.")

st.subheader("3. Les probabilités sont-elles justes en moyenne ?")
st.caption("Part de matchs à plus de 2,5 buts : réalité contre prévisions moyennes. Un écart de plus de "
           "2 points indique un biais, que les xG (moins de buts que de tirs) peuvent créer.")
cal = pd.DataFrame([{"Réalité": f"{S['cal_real']:.1%}", "A : buts": f"{S['cal_A']:.1%}",
                     "B : xG": f"{S['cal_B']:.1%}",
                     "Marché": f"{S['cal_M']:.1%}" if np.isfinite(S["cal_M"]) else "-"}])
st.dataframe(cal, hide_index=True, use_container_width=True)

st.info(
    "À savoir : (1) la perte mesure la qualité des probabilités, pas un gain d'argent : après la marge du "
    "bookmaker, il faut un écart bien plus grand. (2) Pour « les deux équipes marquent » et le score exact, "
    "on ne sait pas si le modèle bat le marché, seulement s'il s'améliore. (3) Pour les xG de la saison en "
    "cours, il faudra une source payante ou un autre fournisseur, avec un modèle d'xG différent. Ces "
    "résultats décrivent le passé et ne garantissent rien.")
