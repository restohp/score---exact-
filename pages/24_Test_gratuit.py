import numpy as np
import pandas as pd
import streamlit as st

import shots_core as sh
from dixon_coles import LEAGUES

st.set_page_config(page_title="Test gratuit", page_icon="🧪", layout="wide")
st.title("🧪 Test gratuit : correction du biais et xG simplifiés")
st.caption(
    "Deux idées sans abonnement, testées en rejouant le passé (le modèle ne voit jamais le match qu'il "
    "prédit). AC = ton modèle actuel dont les taux de buts sont corrigés d'un facteur appris sur les "
    "prévisions passées. S = le même modèle appris sur des xG simplifiés, calculés à partir des tirs et des "
    "tirs cadrés des fichiers football-data (coefficients appris sur le début de la période seulement). "
    "AS = moyenne de A (actuel) et de S. Tout vient de football-data : aucun téléchargement externe."
)

N_SEASONS = 8
codes_all = list(LEAGUES)
default = [c for c in ("E0", "SP1", "I1", "D1", "F1") if c in LEAGUES]


@st.cache_data(ttl=86400, show_spinner=False)
def league_res(code):
    return sh.run_league(code, N_SEASONS)


codes = st.multiselect("Championnats", codes_all, default=default,
                       format_func=lambda c: f"{LEAGUES[c]} ({c})", key="fr_codes")
st.caption("Environ 2 à 4 minutes par championnat la première fois (résultat gardé 24 h). Les championnats "
           "sans colonnes de tirs sont ignorés.")
if st.button("Lancer le test", type="primary", use_container_width=True, key="fr_go"):
    st.session_state["fr_run"] = list(codes)
run = st.session_state.get("fr_run")
if not run:
    st.info("Choisis les championnats puis touche « Lancer le test ».")
    st.stop()

parts, coefs = [], []
bar = st.progress(0.0, text="Rejeu du passé...")
for i, c in enumerate(run):
    bar.progress(i / len(run), text=f"{LEAGUES[c]} ({i + 1}/{len(run)})")
    try:
        R = league_res(c)
        parts.append(R.assign(Championnat=c))
        coefs.append((c, R.attrs.get("coef", [np.nan, np.nan])))
    except Exception as exc:
        st.warning(f"{LEAGUES[c]} : ignoré ({exc}).")
bar.empty()
if not parts:
    st.error("Aucune donnée exploitable.")
    st.stop()

ALL = pd.concat(parts, ignore_index=True)
S = sh.summary(ALL)
st.success(f"{S['n']} matchs prédits (rejeu du passé), {len(parts)} championnat(s).")

st.subheader("1. Quelle version améliore le modèle actuel ?")
st.caption("Perte moyenne : plus petit = mieux. z négatif = meilleur que A sur les mêmes matchs ; -2 ou "
           "moins = différence probablement réelle.")
rows = []
for mk, name in (("x2", "1/N/2"), ("ou", "Plus/moins 2,5 buts"), ("bt", "Les deux équipes marquent"),
                 ("ex", "Score exact")):
    rows.append({"Marché": name, "A : actuel": f"{S[f'A_{mk}']:.4f}",
                 "AC : biais corrigé": f"{S[f'AC_{mk}']:.4f}", "S : xG simplifiés": f"{S[f'S_{mk}']:.4f}",
                 "AS : A + S": f"{S[f'AS_{mk}']:.4f}",
                 "z AC": f"{S[f'z_AC_{mk}']:+.2f}", "z S": f"{S[f'z_S_{mk}']:+.2f}",
                 "z AS": f"{S[f'z_AS_{mk}']:+.2f}"})
st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
zs = {nm: [S[f"z_{nm}_{m}"] for m in ("x2", "ou", "bt", "ex")] for nm in ("AC", "S", "AS")}
good = [nm for nm, v in zs.items() if sum(x <= -2 for x in v) >= 3]
if good:
    st.success("Amélioration nette (z ≤ -2 sur au moins 3 marchés sur 4) pour : " + ", ".join(good) + ".")
else:
    st.warning("Aucune version n'améliore nettement au moins 3 marchés sur 4.")

rows = []
for c in sorted(ALL["Championnat"].unique()):
    s = sh.summary(ALL[ALL["Championnat"] == c])
    rows.append({"Championnat": LEAGUES[c], "Matchs": s["n"],
                 "z AS (1/N/2)": f"{s['z_AS_x2']:+.2f}", "z AS (plus/moins)": f"{s['z_AS_ou']:+.2f}",
                 "z AS (2 équipes)": f"{s['z_AS_bt']:+.2f}", "z AS (score exact)": f"{s['z_AS_ex']:+.2f}",
                 "z AC (score exact)": f"{s['z_AC_ex']:+.2f}"})
st.markdown("**Par championnat**")
st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
blk = (ALL["AS_ex"] - ALL["A_ex"]).groupby(ALL["block"]).mean()
st.caption(f"Régularité (score exact) : AS fait mieux que A sur {int((blk < 0).sum())} périodes de 60 jours "
           f"sur {len(blk)}.")
cf = [f"{LEAGUES[c]} : {v[0]:.2f} par tir cadré, {v[1]:.2f} par autre tir" for c, v in coefs]
st.caption("Coefficients des xG simplifiés. " + " ; ".join(cf))

st.subheader("2. Et face au marché ?")
for mk, name in (("x2", "1/N/2"), ("ou", "Plus/moins 2,5 buts")):
    if S[f"n_{mk}"] < 100 or not np.isfinite(S[f"M_{mk}"]):
        st.info(f"{name} : pas assez de matchs avec cotes pour comparer.")
        continue
    st.markdown(f"**{name}** ({S[f'n_{mk}']} matchs avec cotes de clôture, marge retirée par la méthode de Shin ; "
                "« Marché + AS » = 75 % marché et 25 % AS)")
    t = pd.DataFrame([
        {"Prévision": "Marché", "Perte": f"{S[f'M_{mk}']:.4f}", "Écart vs marché": "-"},
        {"Prévision": "A : actuel", "Perte": f"{S[f'A_m_{mk}']:.4f}", "Écart vs marché": f"{S[f'A_m_{mk}'] - S[f'M_{mk}']:+.4f}"},
        {"Prévision": "AC : biais corrigé", "Perte": f"{S[f'AC_m_{mk}']:.4f}", "Écart vs marché": f"{S[f'AC_m_{mk}'] - S[f'M_{mk}']:+.4f}"},
        {"Prévision": "AS : A + xG simplifiés", "Perte": f"{S[f'AS_m_{mk}']:.4f}",
         "Écart vs marché": f"{S[f'AS_m_{mk}'] - S[f'M_{mk}']:+.4f}"},
        {"Prévision": "Marché + AS", "Perte": f"{S[f'MX_{mk}']:.4f}", "Écart vs marché": f"{S[f'MX_{mk}'] - S[f'M_{mk}']:+.4f}"}])
    st.dataframe(t, hide_index=True, use_container_width=True)
    if S[f"AS_m_{mk}"] < S[f"M_{mk}"] and S[f"z_AS_M_{mk}"] <= -2:
        st.success(f"AS fait mieux que le marché sur {name}. À confirmer en suivi réel avant d'y croire.")
    else:
        st.warning(f"AS ne bat pas le marché sur {name} (écart de {S[f'AS_m_{mk}'] - S[f'M_{mk}']:+.4f}).")
    if S[f"z_MX_{mk}"] <= -2:
        st.info(f"Mélanger un peu de AS au marché l'améliore sur {name} : AS apporte une information que "
                "le marché n'a pas déjà.")

st.subheader("3. Les probabilités sont-elles justes en moyenne ?")
st.caption("Part de matchs à plus de 2,5 buts : réalité contre prévisions moyennes.")
cal = pd.DataFrame([{"Réalité": f"{S['cal_real']:.1%}", "A : actuel": f"{S['cal_A']:.1%}",
                     "AC : biais corrigé": f"{S['cal_AC']:.1%}", "S : xG simplifiés": f"{S['cal_S']:.1%}",
                     "Marché": f"{S['cal_M']:.1%}" if np.isfinite(S["cal_M"]) else "-"}])
st.dataframe(cal, hide_index=True, use_container_width=True)

st.info(
    "À savoir : (1) la perte mesure la qualité des probabilités, pas un gain d'argent. (2) Les xG simplifiés "
    "sont moins précis que les vrais xG ; comparer avec la page « Test buts » (vrais xG, 5 championnats). "
    "(3) Les tirs sont connus après le match : le modèle n'apprend que sur des matchs antérieurs, comme "
    "dans les autres tests. Ces résultats décrivent le passé et ne garantissent rien.")
