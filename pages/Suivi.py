import io
import sqlite3
from argparse import Namespace
from contextlib import redirect_stdout
from datetime import date

import pandas as pd
import streamlit as st

from suivi import DB, conn, log_prediction, cmd_update, cmd_import, brier

SOURCES = ["modele", "forebet", "soccervista", "scoreanalyse", "betscore_free"]

st.title("Suivi des prédictions")
tab1, tab2, tab3 = st.tabs(["Ajouter", "Résultats", "Rapport"])

# ---------------------------------------------------------------- Ajouter
with tab1:
    with st.form("ajout"):
        d = st.date_input("Date du match", date.today())
        league = st.text_input("Code ligue", "F1")
        home = st.text_input("Domicile")
        away = st.text_input("Extérieur")
        source = st.selectbox("Source", SOURCES)
        c1, c2, c3 = st.columns(3)
        ph = c1.number_input("P(1)", 0.0, 1.0, 0.0, 0.01)
        pn = c2.number_input("P(N)", 0.0, 1.0, 0.0, 0.01)
        pa = c3.number_input("P(2)", 0.0, 1.0, 0.0, 0.01)
        pick = st.selectbox("Pick (si pas de probas)", ["", "1", "X", "2"])
        ok = st.form_submit_button("Enregistrer")
    if ok:
        probs = (ph, pn, pa) if ph + pn + pa > 0 else None
        try:
            added = log_prediction(d, league, home, away, source, probs, pick or None)
            st.success("Enregistré" if added else "Déjà enregistré (inchangé)")
        except Exception as e:
            st.error(str(e))

# --------------------------------------------------------------- Résultats
with tab2:
    if st.button("Récupérer les résultats"):
        buf = io.StringIO()
        with redirect_stdout(buf):
            cmd_update(Namespace(season=None))
        st.text(buf.getvalue())

    conn().close()
    db = sqlite3.connect(DB)
    sauve = pd.read_sql(
        "SELECT match_date AS date, league, home, away, source, pick, ph, pd, pa "
        "FROM preds", db)
    db.close()
    st.download_button("Sauvegarder (CSV)", sauve.to_csv(index=False),
                       "suivi_sauvegarde.csv", "text/csv")

    up = st.file_uploader("Restaurer une sauvegarde", type="csv")
    if up and st.button("Importer"):
        with open("restore.csv", "wb") as f:
            f.write(up.getvalue())
        buf = io.StringIO()
        with redirect_stdout(buf):
            cmd_import(Namespace(file="restore.csv"))
        st.text(buf.getvalue())

# ----------------------------------------------------------------- Rapport
with tab3:
    c = conn()
    rows = c.execute("SELECT * FROM preds WHERE result IS NOT NULL").fetchall()
    c.close()
    if not rows:
        st.info("Aucun résultat pour l'instant. Utilisez l'onglet Résultats.")
    else:
        moy = lambda v: round(sum(v) / len(v), 4) if v else None
        lignes = []
        for src in sorted({r["source"] for r in rows}):
            rs = [r for r in rows if r["source"] == src]
            pr = [r for r in rs if r["ph"] is not None]
            both = [r for r in pr if r["qh"] is not None]
            b_src = moy([brier((r["ph"], r["pd"], r["pa"]), r["result"]) for r in both])
            b_mkt = moy([brier((r["qh"], r["qd"], r["qa"]), r["result"]) for r in both])
            lignes.append({
                "Source": src,
                "Matchs": len(rs),
                "Précision %": round(100 * sum(r["pick"] == r["result"] for r in rs) / len(rs), 1),
                "Brier": moy([brier((r["ph"], r["pd"], r["pa"]), r["result"]) for r in pr]),
                "Brier marché": b_mkt,
                "Δ Brier": round(b_src - b_mkt, 4) if both else None,
            })
        st.dataframe(pd.DataFrame(lignes), use_container_width=True)
        st.caption("Δ Brier < 0 : la source bat le marché sur les mêmes matchs.")
