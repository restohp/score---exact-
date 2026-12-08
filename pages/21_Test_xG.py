import numpy as np
import pandas as pd
import streamlit as st

import tune_core as tc
import xg_core as xc
from dixon_coles import LEAGUES

st.set_page_config(page_title="Test xG", page_icon="🧪", layout="wide")
st.title("🧪 Test : les xG améliorent-ils le modèle ?")
st.caption(
    "Les xG (buts attendus) mesurent la qualité des occasions, pas seulement les buts marqués. Cette page "
    "rejoue le passé (le modèle ne voit jamais le match qu'il prédit) avec trois modèles : A = ton modèle "
    "actuel (appris sur les buts), B = le même appris sur les xG, C = la moyenne de A et B. Elle les "
    "compare entre eux, puis à la cote de clôture du marché. Source des xG : archive gratuite xGTables.io "
    "(xG d'Understat), 5 grands championnats, jusqu'à la saison 2025/26."
)

N_SEASONS = 8                      # football-data : 2019/20 à 2026/27 (la saison en cours n'a pas d'xG)
YEARS = list(range(2019, 2026))    # saisons xG disponibles : 2019/20 à 2025/26
codes_all = [c for c in xc.SLUGS if c in LEAGUES]


@st.cache_data(ttl=86400, show_spinner=False)
def league_res(code):
    return xc.run_league(code, YEARS, N_SEASONS)


codes = st.multiselect("Championnats", codes_all, default=codes_all,
                       format_func=lambda c: f"{LEAGUES[c]} ({c})", key="xg_codes")
st.caption("Environ 2 à 4 minutes par championnat la première fois (le résultat est ensuite gardé 24 h). "
           "Les xG sont téléchargés depuis xgtables.io : 7 fichiers par championnat.")
if st.button("Lancer le test", type="primary", use_container_width=True, key="xg_go"):
    st.session_state["xg_run"] = list(codes)
run = st.session_state.get("xg_run")
if not run:
    st.info("Choisis les championnats puis touche « Lancer le test ».")
    st.stop()

parts, notes = [], []
bar = st.progress(0.0, text="Rejeu du passé...")
for i, c in enumerate(run):
    bar.progress(i / len(run), text=f"{LEAGUES[c]} ({i + 1}/{len(run)})")
    try:
        R = league_res(c)
        R = R.assign(Championnat=c)
        parts.append(R)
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
        st.warning(f"{LEAGUES[c]} : seulement {matched} matchs sur {cand} ont pu être rapprochés des xG "
                   "(noms d'équipes ou dates différents). Le résultat est moins fiable.")
    if missing:
        st.caption(f"{LEAGUES[c]} : saisons xG non téléchargées : {', '.join(str(y) for y in missing)}.")

S = xc.summary(ALL)
st.success(f"{S['n']} matchs prédits (rejeu du passé), {len(parts)} championnat(s).")

# ------------------------------------------------------------------ 1. xG contre buts
st.subheader("1. Les xG battent-ils les buts ?")
st.caption("Log-loss : plus c'est petit, mieux c'est (0,98 à 1,00 est un niveau normal pour le 1/N/2). "
           "z négatif = le modèle est meilleur que A sur les mêmes matchs ; -2 ou moins = différence "
           "probablement réelle.")
t1 = pd.DataFrame([
    {"Modèle": "A : buts (actuel)", "Log-loss": f"{S['A']:.4f}", "Écart vs A": "-", "z vs A": "-"},
    {"Modèle": "B : xG", "Log-loss": f"{S['B']:.4f}", "Écart vs A": f"{S['B'] - S['A']:+.4f}",
     "z vs A": f"{S['z_BA']:+.2f}"},
    {"Modèle": "C : moyenne A + B", "Log-loss": f"{S['C']:.4f}", "Écart vs A": f"{S['C'] - S['A']:+.4f}",
     "z vs A": f"{S['z_CA']:+.2f}"}])
st.dataframe(t1, hide_index=True, use_container_width=True)
if S["z_CA"] <= -2 or S["z_BA"] <= -2:
    st.success("Les xG améliorent nettement les prévisions du modèle sur les matchs jamais vus.")
elif S["z_CA"] <= -1 or S["z_BA"] <= -1:
    st.info("Tendance favorable aux xG, mais pas prouvée : ajoute des championnats ou des saisons.")
else:
    st.warning("Aucun gain prouvé : sur ces matchs, les xG n'améliorent pas le modèle.")

rows = []
for c in sorted(ALL["Championnat"].unique()):
    s = xc.summary(ALL[ALL["Championnat"] == c])
    rows.append({"Championnat": LEAGUES[c], "Matchs": s["n"], "A : buts": f"{s['A']:.4f}",
                 "B : xG": f"{s['B']:.4f}", "C : moyenne": f"{s['C']:.4f}",
                 "B mieux que A ?": "oui" if s["B"] < s["A"] else "non", "z B vs A": f"{s['z_BA']:+.2f}"})
st.markdown("**Par championnat**")
st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
blk = (ALL["C"] - ALL["A"]).groupby(ALL["block"]).mean()
st.caption(f"Régularité : C fait mieux que A sur {int((blk < 0).sum())} périodes de 60 jours sur {len(blk)}. "
           "Un vrai gain se voit sur la plupart des périodes, pas sur quelques-unes seulement.")

# ------------------------------------------------------------------ 2. contre le marché
st.subheader("2. Et face au marché ?")
if S["n_market"] < 100 or not np.isfinite(S["M"]):
    st.info("Pas assez de matchs avec cotes de clôture pour comparer au marché.")
else:
    st.caption(f"{S['n_market']} matchs avec cotes de clôture (marge du bookmaker retirée par la méthode "
               "de Shin). « Marché + C » = 75 % marché et 25 % modèle C.")
    t2 = pd.DataFrame([
        {"Prévision": "Marché", "Log-loss": f"{S['M']:.4f}", "Écart vs marché": "-", "z": "-"},
        {"Prévision": "A : buts (actuel)", "Log-loss": f"{S['A_m']:.4f}", "Écart vs marché": f"{S['A_m'] - S['M']:+.4f}",
         "z": f"{S['z_AM']:+.2f}"},
        {"Prévision": "C : buts + xG", "Log-loss": f"{S['C_m']:.4f}", "Écart vs marché": f"{S['C_m'] - S['M']:+.4f}",
         "z": f"{S['z_CM']:+.2f}"},
        {"Prévision": "Marché + C", "Log-loss": f"{S['MC']:.4f}", "Écart vs marché": f"{S['MC'] - S['M']:+.4f}",
         "z": f"{S['z_MCM']:+.2f}"}])
    st.dataframe(t2, hide_index=True, use_container_width=True)
    if S["C_m"] < S["M"] and S["z_CM"] <= -2:
        st.success("Le modèle C fait mieux que le marché sur ces matchs. À confirmer sur d'autres saisons et "
                   "en suivi réel avant d'y croire.")
    else:
        gap = S["C_m"] - S["M"]
        st.warning(f"Le modèle C ne bat pas le marché (écart de {gap:+.4f} en log-loss, le marché est "
                   "meilleur). Attendu : la cote de clôture est très difficile à battre.")
    if S["z_MCM"] <= -2:
        st.info("Mélanger un peu de modèle au marché améliore la prévision : le modèle apporte une "
                "information que le marché n'a pas déjà.")

st.info(
    "À savoir : (1) la log-loss mesure la qualité des probabilités, pas un gain d'argent ; un modèle peut "
    "avoir une meilleure log-loss et ne rien gagner après la marge du bookmaker. (2) Ce test utilise les xG "
    "d'Understat après le match : en vrai il faut les xG des matchs précédents, que ce test utilise bien "
    "(le modèle n'apprend que sur des matchs antérieurs). (3) Pour les xG de la saison en cours, il faudra "
    "une source payante ou un autre fournisseur, avec un modèle de xG différent. Ces résultats décrivent "
    "le passé et ne garantissent rien.")
