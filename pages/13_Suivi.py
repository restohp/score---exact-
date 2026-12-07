import pandas as pd
import streamlit as st

import calendrier_core as cc
import pro_core as pc
import import_core as ic
import suivi_core as sc
from dixon_coles import LEAGUES, load_league
from fixtures import load_fixtures

st.set_page_config(page_title="Suivi des pronostics", page_icon="📋", layout="wide")
st.title("📋 Suivi des pronostics")
st.caption(
    "Note les scores annoncés par Forebet, Soccer-Vista, Score Analyse et BetScore à côté de ceux du "
    "modèle pro. Après les matchs, l'appli récupère les vrais scores et te dit qui a eu raison, "
    "sur la durée. Une source n'est jamais crue sur parole : seul le suivi compte."
)

if "suivi_store" not in st.session_state:
    st.session_state["suivi_store"] = sc.empty_store()
store = st.session_state["suivi_store"]
today = pd.Timestamp.today().normalize()


@st.cache_data(ttl=43200, show_spinner=False)
def pro_build(code):
    return pc.build(code)


@st.cache_data(ttl=3600, show_spinner=False)
def upcoming():
    return load_fixtures()


@st.cache_data(ttl=1800, show_spinner=False)
def results_of(code):
    return load_league(code, n_seasons=2)


def model_rows(code, day_ts):
    res = pro_build(code)
    df, cal, info = res["df"], res["cal"], res["info"]
    cutoff = cc.cutoff_for(df, day_ts)
    model = pc.fit_model(df, info["w"], cutoff)
    rows_m, _ = cc.collect(code, df, upcoming(), model, day_ts, day_ts)
    out = []
    for r in sorted(rows_m, key=lambda r: r["home"]):
        s = pc.predict(model, cal, r["home"], r["away"])
        out.append({"Domicile": r["home"], "Extérieur": r["away"],
                    "Modèle pro": f"{s['score'][0]}-{s['score'][1]}",
                    "Forebet": "", "Soccer-Vista": "", "Score Analyse": "", "BetScore": "",
                    "_p": tuple(float(v) for v in s["p"])})
    return out


# ---------------------------------------------------------------------- sauvegarde
st.subheader("1. Ta sauvegarde")
st.warning(
    "L'appli n'a pas de disque : si elle redémarre, le suivi en mémoire est perdu. "
    "Après chaque ajout, touche « Télécharger ma sauvegarde » ; au retour, charge-la ici."
)
up = st.file_uploader("Charger une sauvegarde (CSV)", key="suivi_up")
if up is not None and st.button("Fusionner cette sauvegarde", key="suivi_merge"):
    try:
        st.session_state["suivi_store"], a, u = sc.add_rows(store, sc.from_csv(up.getvalue()))
        store = st.session_state["suivi_store"]
        st.success(f"{a} matchs ajoutés, {u} complétés.")
    except Exception as exc:
        st.error(f"Fichier illisible ({exc}).")
c1, c2 = st.columns(2)
c1.metric("Matchs suivis", len(store))
c2.metric("Matchs terminés", int(store["hg"].notna().sum()))
st.download_button("Télécharger ma sauvegarde", data=sc.to_csv(store),
                   file_name=f"suivi_{today:%Y-%m-%d}.csv", mime="text/csv",
                   use_container_width=True, key="suivi_dl")

# ---------------------------------------------------------------------- ajout
st.divider()
st.subheader("2. Ajouter les pronostics d'un jour")
codes_sel = st.multiselect("Championnats", list(LEAGUES), default=list(LEAGUES),
                           format_func=lambda c: f"{LEAGUES[c]} ({c})", key="suivi_codes")
day = st.date_input("Jour des matchs", value=today.date(), format="DD/MM/YYYY", key="suivi_day")
st.caption("Tous les championnats sont cochés par défaut. Le modèle pro met 2 à 5 minutes par championnat "
           "la première fois (le résultat est ensuite gardé 12 h) : retire ceux qui n'ont pas de match "
           "ce jour-là pour aller plus vite.")
if st.button("Charger les matchs et le modèle pro", type="primary", use_container_width=True,
             key="suivi_load"):
    all_rows, failed = [], []
    bar = st.progress(0.0, text="Le modèle pro se prépare...")
    for i, c in enumerate(codes_sel):
        bar.progress(i / max(1, len(codes_sel)), text=f"{LEAGUES[c]} ({i + 1}/{len(codes_sel)})")
        try:
            for r in model_rows(c, pd.Timestamp(day)):
                r["_code"] = c
                r["Champ."] = c
                all_rows.append(r)
        except Exception as exc:
            failed.append(f"{LEAGUES[c]} ({exc})")
    bar.empty()
    st.session_state["suivi_draft"] = {"day": str(day), "rows": all_rows}
    st.session_state.pop("suivi_editor", None)
    if failed:
        st.warning("Non chargés : " + " ; ".join(failed))

draft = st.session_state.get("suivi_draft")
if draft:
    if not draft["rows"]:
        st.info("Aucun match ce jour-là pour ces championnats.")
    else:
        st.caption(f"{len(draft['rows'])} match(s) le {draft['day']}. Écris le score annoncé par chaque "
                   "source, par exemple 2-1. Laisse vide si la source n'a rien annoncé.")
        table = pd.DataFrame([{k: v for k, v in r.items() if not k.startswith("_")} for r in draft["rows"]])
        table = table[["Champ.", "Domicile", "Extérieur", "Modèle pro",
                       "Forebet", "Soccer-Vista", "Score Analyse", "BetScore"]]
        edited = st.data_editor(
            table, hide_index=True, use_container_width=True, key="suivi_editor",
            disabled=["Champ.", "Domicile", "Extérieur", "Modèle pro"],
            column_config={c: st.column_config.TextColumn(c, help="ex : 2-1")
                           for c in ["Forebet", "Soccer-Vista", "Score Analyse", "BetScore"]})
        if st.button("Enregistrer ces pronostics", use_container_width=True, key="suivi_save"):
            new = []
            for (_, e), r in zip(edited.iterrows(), draft["rows"]):
                p = r["_p"]
                new.append({"date": draft["day"], "league": r["_code"], "home": e["Domicile"],
                            "away": e["Extérieur"], "model": e["Modèle pro"],
                            "forebet": e["Forebet"], "soccervista": e["Soccer-Vista"],
                            "scoreanalyse": e["Score Analyse"], "betscore": e["BetScore"],
                            "p1": p[0], "pn": p[1], "p2": p[2]})
            bad = [f"{n['home']} - {n['away']} ({k})" for n in new
                   for k in sc.EXTERNAL if str(n[k]).strip() and not sc.parse_score(n[k])]
            if bad:
                st.error("Score illisible, écris-le sous la forme 2-1 : " + " ; ".join(bad[:6]))
            else:
                st.session_state["suivi_store"], a, u = sc.add_rows(store, pd.DataFrame(new))
                store = st.session_state["suivi_store"]
                st.success(f"{a} matchs ajoutés, {u} complétés. Pense à télécharger ta sauvegarde.")

# ---------------------------------------------------------------------- import
st.divider()
st.subheader("3. Importer les pronostics d'autres applications (CSV)")
st.caption("Fichier avec les colonnes : date, league, home, away, source, score (une ligne par match et par "
           "source ; source = forebet, soccervista, scoreanalyse ou betscore). Les noms d'équipes sont "
           "rapprochés de ceux déjà présents dans ton suivi (même jour, à 1 jour près). Charge d'abord "
           "les matchs du modèle (partie 2), puis l'import : sinon les matchs arrivent comme « nouveaux ».")
ext_up = st.file_uploader("Fichier de pronostics externes (CSV)", key="suivi_ext")
if ext_up is not None and st.button("Importer ce fichier", key="suivi_ext_go", use_container_width=True):
    try:
        ext = ic.read_external(ext_up.getvalue())
        st.session_state["suivi_store"], rep = ic.merge_external(store, ext)
        store = st.session_state["suivi_store"]
        ok = sum(r["état"].startswith("rapproché") for r in rep)
        new = sum(r["état"].startswith("nouveau") for r in rep)
        ko = len(rep) - ok - new
        st.success(f"{ok} score(s) rapproché(s), {new} nouveau(x) match(s), {ko} ligne(s) ignorée(s). "
                   "Pense à télécharger ta sauvegarde.")
        det = pd.DataFrame(rep)[["date", "home", "away", "source", "score", "état"]]
        det.columns = ["Date", "Domicile", "Extérieur", "Source", "Score", "Résultat"]
        st.dataframe(det, hide_index=True, use_container_width=True)
        if new:
            st.caption("« Nouveau match » : le nom n'a pas été reconnu. Corrige-le dans « Corriger ou "
                       "supprimer des lignes » (en bas), sinon le match sera en double.")
    except Exception as exc:
        st.error(f"Fichier illisible ({exc}).")

# ---------------------------------------------------------------------- résultats
st.divider()
st.subheader("4. Récupérer les vrais scores")
pending = store[store["hg"].isna() & (pd.to_datetime(store["date"]) <= today)]
st.caption(f"{len(pending)} match(s) passé(s) sans résultat.")
if st.button("Mettre à jour les résultats", use_container_width=True, key="suivi_upd",
             disabled=pending.empty):
    total = 0
    cur = st.session_state["suivi_store"]
    for lg in sorted(pending["league"].unique()):
        try:
            cur, n = sc.update_results(cur, results_of(lg), today)
            total += n
        except Exception as exc:
            st.warning(f"{lg} : résultats indisponibles ({exc}).")
    st.session_state["suivi_store"] = cur
    store = cur
    st.success(f"{total} résultat(s) récupéré(s). Les fichiers gratuits sont parfois en retard "
               "d'un jour ou deux : réessaie plus tard pour les autres.")

# ---------------------------------------------------------------------- rapport
st.divider()
st.subheader("5. Qui a raison ?")
main, h2h = sc.report(store)
if main.empty:
    st.info("Aucun match terminé pour l'instant. Ajoute des pronostics, attends les matchs, "
            "puis mets à jour les résultats.")
else:
    pct_cols = ["Score exact", "1/N/2 juste", "+2,5 juste", "GG/NG juste"]
    shown = main.copy()
    for c in pct_cols:
        shown[c] = shown[c].map(lambda v: f"{v:.0%}")
    shown["Erreur moy. buts"] = shown["Erreur moy. buts"].map(lambda v: f"{v:.2f}")
    st.dataframe(shown, hide_index=True, use_container_width=True)
    st.caption("Repères : au hasard, un score exact tombe environ 1 fois sur 10 ; un pronostic 1/N/2 "
               "fondé sur le favori est juste environ 5 fois sur 10. « Erreur moy. buts » = écart moyen "
               "entre le total de buts annoncé et le total réel (plus petit = mieux).")
    if (main["Matchs"] < 100).any():
        st.warning("Moins de 100 matchs pour au moins une source : l'écart entre deux sources peut "
                   "n'être que du hasard. Ne conclus rien avant 100 à 200 matchs (voir la "
                   "« Fourchette 1/N/2 », très large tant qu'il y a peu de matchs).")
    if not h2h.empty:
        st.markdown("**Le modèle pro contre chaque source, sur les mêmes matchs**")
        hh = h2h.copy()
        for c in ["Modèle 1/N/2", "Source 1/N/2", "Modèle score exact", "Source score exact"]:
            hh[c] = hh[c].map(lambda v: f"{v:.0%}")
        st.dataframe(hh, hide_index=True, use_container_width=True)
        st.caption("« Modèle seul juste » : matchs où le modèle avait le bon résultat 1/N/2 et pas la "
                   "source. Si les deux colonnes « seul juste » sont proches, il n'y a pas de "
                   "meilleur des deux.")

# ---------------------------------------------------------------------- corrections
with st.expander("Corriger ou supprimer des lignes"):
    fixed = st.data_editor(store, num_rows="dynamic", use_container_width=True, key="suivi_fix",
                           hide_index=True)
    if st.button("Appliquer mes corrections", key="suivi_apply"):
        st.session_state["suivi_store"] = sc.normalize(fixed)
        st.success("Corrections appliquées. Télécharge ta sauvegarde.")

st.caption("Suivi à but d'analyse. Aucun de ces pronostics n'est un conseil de pari.")
