import pandas as pd
import streamlit as st

import tune_core as tc
from dixon_coles import LEAGUES

st.set_page_config(page_title="Réglage du moteur", page_icon="🔧", layout="wide")
st.title("🔧 Réglage du moteur")
st.caption(
    "Banc d'essai : (1) le moteur Dixon-Coles peut-il être mieux réglé (oubli des vieux matchs, "
    "régularisation) ? (2) quel est l'écart RÉEL avec le marché, en utilisant les cotes de clôture "
    "et plusieurs façons de retirer la marge du bookmaker ? Cette page ne modifie rien dans tes "
    "autres pages."
)


@st.cache_data(ttl=43200, show_spinner=False)
def full_data(code):
    return tc.load_full(code, n_seasons=5)


code = st.selectbox("Championnat", list(LEAGUES), index=list(LEAGUES).index("E0"),
                    format_func=lambda c: f"{LEAGUES[c]} ({c})", key="tune_code")
if st.button("Lancer le test", type="primary", use_container_width=True, key="tune_go"):
    st.session_state["tune_code_run"] = code

code_run = st.session_state.get("tune_code_run")
if not code_run:
    st.info("Choisis un championnat puis touche « Lancer le test » (1 à 3 minutes).")
    st.stop()

try:
    with st.spinner("Chargement des matchs et des cotes..."):
        full = full_data(code_run)
    bar = st.progress(0.0, text="Test de 20 réglages sur des matchs jamais vus...")
    grid = tc.oos_grid(full, progress=lambda f: bar.progress(min(f, 1.0))) \
        if f"grid_{code_run}" not in st.session_state else st.session_state[f"grid_{code_run}"]
    st.session_state[f"grid_{code_run}"] = grid
    bar.empty()
    rep = tc.tune_report(grid)
except Exception as exc:
    st.error(f"Impossible de faire le test pour ce championnat ({exc}).")
    st.stop()

st.subheader(f"{LEAGUES[code_run]} : le réglage actuel est-il le bon ?")
best, dflt = rep["best"], rep["default"]
st.markdown(
    f"- Matchs testés : **{rep['n_tune'] + rep['n_conf']}** (moitié pour choisir, moitié pour confirmer).\n"
    f"- Réglage actuel : oubli **{dflt[0]}**, régularisation **{dflt[1]}**.\n"
    f"- Meilleur réglage trouvé sur la 1re moitié : oubli **{best[0]}**, régularisation **{best[1]}**."
)
if best == dflt:
    st.success("Le réglage actuel est déjà le meilleur de la grille. Rien à changer pour cette ligue.")
else:
    z, gain = rep["z_conf"], rep["gain_conf"]
    st.metric("Gain de log-loss sur la 2e moitié (jamais vue par le choix)", f"{gain:+.4f}",
              help="Négatif = le nouveau réglage se trompe moins")
    st.markdown(f"**z de confirmation : {z:+.2f}** ; meilleur sur **{rep['blocks_better']} période(s) sur "
                f"{rep['blocks']}**.")
    if z < -2 and rep["blocks_better"] > rep["blocks"] / 2:
        st.success("Amélioration confirmée sur des matchs que le choix n'a jamais vus, et stable dans "
                   "le temps : ce réglage mérite d'être adopté pour cette ligue.")
    elif z < 0:
        st.warning("Amélioration possible mais pas prouvée (z au-dessus de -2). On ne change rien.")
    else:
        st.error("Le meilleur réglage de la 1re moitié ne confirme pas : c'était du hasard. On ne change rien.")
if rep["skipped"]:
    st.caption(f"{rep['skipped']} match(s) ignoré(s) car une équipe (souvent promue) n'avait aucun "
               "historique : le modèle ne sait pas la prédire.")
with st.expander("Les 20 réglages testés"):
    sc_ = rep["scores"].copy()
    sc_["log-loss (choix)"] = sc_["log-loss (choix)"].map(lambda v: f"{v:.4f}")
    sc_["log-loss (confirmation)"] = sc_["log-loss (confirmation)"].map(lambda v: f"{v:.4f}")
    st.dataframe(sc_, hide_index=True, use_container_width=True)

st.subheader("L'écart réel avec le marché")
mk = tc.market_report(grid, full, best, dflt)
if mk is None:
    st.info("Pas assez de matchs avec cotes pour comparer au marché dans cette ligue.")
else:
    srcs = ", ".join(f"{k} : {v}" for k, v in mk["src"].items())
    st.caption(f"{mk['n']} matchs avec cotes. Source des cotes : {srcs}.")
    t = pd.DataFrame(mk["rows"])
    for c in ("log-loss modèle", "log-loss marché", "Écart"):
        t[c] = t[c].map(lambda v: f"{v:.4f}")
    t["z (négatif = modèle meilleur)"] = t["z (négatif = modèle meilleur)"].map(lambda v: f"{v:+.2f}")
    st.dataframe(t, hide_index=True, use_container_width=True)
    st.caption("Log-loss : plus petit = meilleur. « Écart » positif = le modèle est moins bon que le "
               "marché. Les cotes de clôture sont les plus précises : si l'écart est plus grand qu'avec les "
               "cotes d'avant-match, c'est que ton comparatif précédent était trop flatteur pour le modèle.")
st.caption("Ces tests décrivent le passé. Ils n'autorisent pas à parier : seul le suivi sur de "
           "nouveaux matchs le fera.")
