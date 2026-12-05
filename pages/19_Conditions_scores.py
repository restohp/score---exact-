import numpy as np
import pandas as pd
import streamlit as st

import conditions_core as cn
import tune_core as tc
from dixon_coles import LEAGUES, probs_1x2

st.set_page_config(page_title="Conditions des scores", page_icon="🔬", layout="wide")
st.title("🔬 Quand un score exact tombe-t-il ?")
st.caption(
    "Cette page cherche dans quelles conditions les scores exacts annoncés se réalisent : matchs à "
    "+2,5 ou -2,5 buts, GG ou NG, poids du top 3, confiance du score, force du favori. Les résultats "
    "sont classés par championnat. Deux sources : le rejeu du passé (des milliers de matchs, fiable) "
    "et tes listes du jour téléchargées (peu de matchs au début, mais ce sont tes vrais pronostics)."
)


@st.cache_data(ttl=86400, show_spinner=False)
def oos_for(code, test_frac=0.4, block_days=60, min_train=600):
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
        m = tc.DixonColesTuned(*tc.DEFAULT).fit(d[d["Date"] < a], ref_date=a)
        for t in test.itertuples():
            if t.HomeTeam not in m.idx or t.AwayTeam not in m.idx:
                continue
            M = m.score_matrix(t.HomeTeam, t.AwayTeam)
            p = probs_1x2(M)
            pick = int(np.argmax(p))
            ii, jj = np.indices(M.shape)
            mask = (ii > jj) if pick == 0 else ((ii == jj) if pick == 1 else (ii < jj))
            ci, cj = np.unravel_index(np.argmax(np.where(mask, M, -1.0)), M.shape)
            flat = np.sort(M.ravel())[::-1]
            top3 = set(np.argsort(M.ravel())[::-1][:3])
            real = (int(t.FTHG), int(t.FTAG))
            rows.append({
                "Championnat": code, "Date": t.Date, "pred": f"{ci}-{cj}",
                "p_cons": float(M[ci, cj]), "hit_cons": int((ci, cj) == real),
                "p_top3": float(flat[:3].sum()),
                "hit_top3": int(min(real[0], M.shape[0] - 1) * M.shape[1] + min(real[1], M.shape[1] - 1) in top3),
                "p_fav": float(p.max()),
                "p_o25": float(M[(ii + jj) >= 3].sum()),
                "p_gg": float(M[1:, 1:].sum()),
            })
    return pd.DataFrame(rows)


def show_analysis(R, key):
    R = cn.add_buckets(R)
    n = len(R)
    k = int(R["hit_cons"].sum())
    lo, hi = cn.wilson(k, n)
    c1, c2, c3 = st.columns(3)
    c1.metric("Matchs analysés", n)
    c2.metric("Score exact", f"{k / n:.1%}", f"{lo:.1%} à {hi:.1%}", delta_color="off")
    c3.metric("Vrai score dans le top 3", f"{R['hit_top3'].mean():.1%}")
    if n < 300:
        st.warning(f"Seulement {n} matchs : les écarts ci-dessous peuvent être du simple hasard. "
                   "Compte au moins 300 à 500 matchs avant de tirer une règle.")

    st.subheader("1. Quelles conditions comptent le plus ?")
    rk = cn.rank_conditions(R)
    if rk.empty:
        st.info("Pas assez de matchs pour comparer les conditions.")
    else:
        shown = rk.copy()
        shown["Score exact"] = shown["Score exact"].map(lambda v: f"{v:.1%}")
        shown["Reste des matchs"] = shown["Reste des matchs"].map(lambda v: f"{v:.1%}")
        shown["z"] = shown["z"].map(lambda v: f"{v:+.2f}")
        st.dataframe(shown, hide_index=True, use_container_width=True)
        st.caption("Chaque ligne compare une condition au reste des matchs. z au-dessus de +3 : écart très "
                   "probablement réel ; z en dessous de -3 : la condition est à éviter. Entre -2 et +2 : "
                   "aucune différence prouvée. On teste plusieurs conditions à la fois, donc on exige 3 "
                   "plutôt que 2.")

    st.subheader("2. Détail par condition")
    for col, name in cn.FEATURES.items():
        st.markdown(f"**{name}**")
        t = cn.table_by(R, col)
        if t.empty:
            continue
        t["Score exact"] = t["Score exact"].map(lambda v: f"{v:.1%}")
        t["Gain vs tous (pt)"] = t["Gain vs tous (pt)"].map(lambda v: f"{v:+.1f}")
        t["Vrai score dans le top 3"] = t["Vrai score dans le top 3"].map(lambda v: f"{v:.1%}")
        st.dataframe(t, hide_index=True, use_container_width=True)

    st.subheader("3. Les deux conditions ensemble")
    st.dataframe(cn.cross(R), hide_index=True, use_container_width=True)
    st.caption("Taux de score exact selon que le modèle prévoit un match fermé ou ouvert (+2,5 / -2,5) et "
               "que les deux équipes marquent ou non (GG / NG). « — » : moins de 30 matchs.")

    st.subheader("4. Quels scores annoncés tombent le plus ?")
    bp = cn.by_pred(R)
    if not bp.empty:
        bp["Taux"] = bp["Taux"].map(lambda v: f"{v:.1%}")
        bp["Probabilité moyenne donnée"] = bp["Probabilité moyenne donnée"].map(lambda v: f"{v:.1%}")
        st.dataframe(bp, hide_index=True, use_container_width=True)
        st.caption("Si « Taux » est proche de « Probabilité moyenne donnée », le modèle est honnête sur ce "
                   "score. Un écart durable signalerait un score que le modèle surestime ou sous-estime.")

    st.subheader("5. Classement par championnat")
    if R["Championnat"].nunique() < 2:
        st.info("Un seul championnat dans ces données.")
    bl = cn.by_league(R)
    st.dataframe(bl, hide_index=True, use_container_width=True)
    st.caption("Chaque case : taux de score exact et nombre de matchs. « — » : moins de 30 matchs, trop "
               "peu pour comparer.")
    st.download_button("Télécharger ces résultats par championnat (CSV)", bl.to_csv(index=False).encode("utf-8"),
                       file_name="conditions_par_championnat.csv", mime="text/csv", key=f"dl_{key}",
                       use_container_width=True)

    st.info(
        "À savoir pour bien lire ces tableaux : les conditions sont liées entre elles. Un match fermé "
        "(-2,5, NG) a peu de scores possibles (0-0, 1-0, 0-1, 1-1), donc chacun a plus de chances de "
        "tomber. Un match ouvert répartit ses probabilités sur beaucoup de scores. C'est pourquoi le score "
        "exact tombe plus souvent dans les matchs fermés : ce n'est pas un défaut du modèle, c'est la "
        "mécanique du football. Ces résultats décrivent le passé et ne garantissent rien.")


tab1, tab2 = st.tabs(["Rejeu du passé", "Mes listes du jour (CSV)"])

with tab1:
    defaults = [c for c in ("E0", "D1", "SP1", "I1", "F1") if c in LEAGUES]
    codes = st.multiselect("Championnats", list(LEAGUES), default=defaults,
                           format_func=lambda c: f"{LEAGUES[c]} ({c})", key="cd_codes")
    if st.button("Lancer l'analyse", type="primary", use_container_width=True, key="cd_go"):
        st.session_state["cd_run"] = list(codes)
    run = st.session_state.get("cd_run")
    if not run:
        st.info("Choisis des championnats puis touche « Lancer l'analyse » (environ 1 minute par "
                "championnat la première fois, instantané ensuite).")
    else:
        parts, bar = [], st.progress(0.0, text="Rejeu du passé...")
        for i, code in enumerate(run):
            try:
                parts.append(oos_for(code))
            except Exception as exc:
                st.warning(f"{LEAGUES[code]} : ignoré ({exc}).")
            bar.progress((i + 1) / len(run))
        bar.empty()
        parts = [p for p in parts if not p.empty]
        if not parts:
            st.error("Aucune donnée exploitable.")
        else:
            show_analysis(pd.concat(parts, ignore_index=True), "past")

with tab2:
    st.write("Charge les fichiers CSV téléchargés depuis « Liste du jour » **après** les matchs, pour que "
             "les vrais scores y figurent. Plusieurs fichiers possibles ; un match en double n'est compté "
             "qu'une fois (la version la plus récente).")
    ups = st.file_uploader("Fichiers CSV", type=["csv"], accept_multiple_files=True, key="cd_up")
    if ups:
        try:
            frames = [pd.read_csv(u) for u in ups]
            R2 = cn.from_daily_csv(frames)
            if R2.empty:
                st.info("Aucun match joué dans ces fichiers (les vrais scores sont vides).")
            else:
                show_analysis(R2, "daily")
        except Exception as exc:
            st.error(f"Fichiers illisibles ({exc}). Utilise les CSV de « Liste du jour ».")
    else:
        st.info("Aucun fichier chargé.")
