import numpy as np
import pandas as pd
import streamlit as st

import tune_core as tc
from dixon_coles import LEAGUES, probs_1x2

st.set_page_config(page_title="Tri des scores", page_icon="🎯", layout="wide")
st.title("🎯 Tri des scores exacts")
st.caption(
    "Question : parmi tous les scores que le modèle annonce, peut-on repérer ceux qui sont plus "
    "fiables que les autres ? La page rejoue le passé (le modèle ne voit jamais le match qu'il "
    "prédit), note pour chaque match la probabilité du score annoncé, puis vérifie si les scores "
    "annoncés avec une forte probabilité tombent réellement plus souvent. Rien n'est supposé."
)


@st.cache_data(ttl=43200, show_spinner=False)
def full_data(code):
    return tc.load_full(code, n_seasons=5)


def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


def score_oos(df, code, test_frac=0.4, block_days=60, min_train=600):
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
            ui, uj = np.unravel_index(np.argmax(M), M.shape)
            flat = np.sort(M.ravel())[::-1]
            top3 = set(np.argsort(M.ravel())[::-1][:3])
            real = (int(t.FTHG), int(t.FTAG))
            rows.append({
                "Championnat": code, "Date": t.Date,
                "p_cons": float(M[ci, cj]), "hit_cons": int((ci, cj) == real),
                "p_libre": float(M[ui, uj]), "hit_libre": int((ui, uj) == real),
                "p_top3": float(flat[:3].sum()),
                "hit_top3": int(min(real[0], M.shape[0] - 1) * M.shape[1] + min(real[1], M.shape[1] - 1) in top3),
                "p_fav": float(p.max()),
            })
    return pd.DataFrame(rows)


defaults = [c for c in ("E0", "D1", "SP1", "I1", "F1") if c in LEAGUES]
codes = st.multiselect("Championnats à regrouper (plus il y en a, plus le test est fiable)",
                       list(LEAGUES), default=defaults, format_func=lambda c: f"{LEAGUES[c]} ({c})",
                       key="tri_codes")
if st.button("Lancer le test", type="primary", use_container_width=True, key="tri_go"):
    st.session_state["tri_run"] = list(codes)
run = st.session_state.get("tri_run")
if not run:
    st.info("Choisis des championnats puis touche « Lancer le test » (environ 1 minute par championnat).")
    st.stop()

parts, bar = [], st.progress(0.0, text="Rejeu du passé...")
for k, code in enumerate(run):
    try:
        parts.append(score_oos(full_data(code), code))
    except Exception as exc:
        st.warning(f"{LEAGUES[code]} : ignoré ({exc}).")
    bar.progress((k + 1) / len(run))
bar.empty()
if not parts:
    st.error("Aucune donnée exploitable.")
    st.stop()
R = pd.concat(parts, ignore_index=True)
n = len(R)

st.subheader(f"{n} matchs prédits dans le passé, {len(parts)} championnat(s)")
c1, c2, c3 = st.columns(3)
for col, (lab, h) in zip((c1, c2, c3), (("Score exact, imposé par le 1/N/2 (carte)", "hit_cons"),
                                        ("Score exact le plus probable (libre)", "hit_libre"),
                                        ("Le vrai score est dans le top 3", "hit_top3"))):
    k = int(R[h].sum())
    lo, hi = wilson(k, n)
    col.metric(lab, f"{k / n:.1%}", f"{lo:.1%} à {hi:.1%}", delta_color="off")
st.caption("Au hasard pur, deviner un score exact tomberait bien en dessous de 10 %. La fourchette donne "
           "l'incertitude du chiffre.")

st.subheader("Un score annoncé avec une forte probabilité tombe-t-il plus souvent ?")
R["Tranche"] = pd.qcut(R["p_cons"], 5, duplicates="drop")
g = R.groupby("Tranche", observed=True).agg(Matchs=("hit_cons", "size"), Annoncé=("p_cons", "mean"),
                                            Réel=("hit_cons", "mean"), Touchés=("hit_cons", "sum")).reset_index()
g["Fourchette réelle"] = [f"{wilson(int(k), int(m))[0]:.1%} à {wilson(int(k), int(m))[1]:.1%}"
                          for k, m in zip(g["Touchés"], g["Matchs"])]
show = g[["Matchs", "Annoncé", "Réel", "Fourchette réelle"]].copy()
show.insert(0, "Groupe", ["1 (le moins sûr)"] + [str(i) for i in range(2, len(g))] + ["5 (le plus sûr)"][:1]
            if len(g) == 5 else [str(i + 1) for i in range(len(g))])
show["Annoncé"] = show["Annoncé"].map(lambda v: f"{v:.1%}")
show["Réel"] = show["Réel"].map(lambda v: f"{v:.1%}")
st.dataframe(show, hide_index=True, use_container_width=True)
st.caption("« Annoncé » = probabilité que le modèle donnait au score choisi. « Réel » = fréquence à laquelle "
           "il est vraiment tombé. Si « Réel » monte avec « Annoncé », le tri fonctionne.")

st.subheader("Que gagne-t-on en ne gardant que les matchs les plus sûrs ?")
rows = []
base = R["hit_cons"].mean()
for share in (0.10, 0.20, 0.30, 0.50, 1.0):
    cut = R["p_cons"].quantile(1 - share)
    S = R[R["p_cons"] >= cut] if share < 1 else R
    k, m = int(S["hit_cons"].sum()), len(S)
    lo, hi = wilson(k, m)
    rows.append({"On garde": f"les {int(share * 100)} % les plus sûrs" if share < 1 else "tous les matchs",
                 "Matchs": m, "Scores exacts": f"{k / m:.1%}", "Fourchette": f"{lo:.1%} à {hi:.1%}",
                 "Gain vs tous": f"{(k / m - base) * 100:+.1f} pt"})
st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)

top = R[R["p_cons"] >= R["p_cons"].quantile(0.8)]
rest = R[R["p_cons"] < R["p_cons"].quantile(0.8)]
k1, n1, k2, n2 = int(top["hit_cons"].sum()), len(top), int(rest["hit_cons"].sum()), len(rest)
pp = (k1 + k2) / (n1 + n2)
se = np.sqrt(pp * (1 - pp) * (1 / n1 + 1 / n2))
z = (k1 / n1 - k2 / n2) / se if se > 0 else 0.0
st.markdown(f"**Test : les 20 % les plus sûrs contre les 80 % restants : z = {z:+.2f}** "
            "(au-dessus de +2 = le tri apporte quelque chose de réel).")
if z > 2:
    st.success("Le tri fonctionne : les scores annoncés avec une forte probabilité tombent nettement plus "
               "souvent. On peut classer les matchs par « confiance du score » et ne garder que les meilleurs.")
elif z > 1:
    st.warning("Tendance positive mais pas prouvée. Ajoute des championnats ou attends plus de matchs.")
else:
    st.error("Aucun tri fiable : annoncer un score avec 14 % ou 10 % de probabilité ne change pas ce qui "
             "tombe. Le score exact reste surtout une question de chance.")
st.caption("Ces tests décrivent le passé et ne garantissent rien. Un score exact tombe rarement, même "
           "sélectionné.")
