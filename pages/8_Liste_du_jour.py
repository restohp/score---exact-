import html
import importlib

import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Liste du jour", page_icon="📋", layout="wide")

_NEEDED = {"sim_core": ["predict_row"],
           "calendrier_core": ["fit_before", "cutoff_for", "collect", "fr_date"],
           "dixon_coles": ["load_league", "LEAGUES"],
           "fixtures": ["load_fixtures"]}
_problems = []
for _mod, _names in _NEEDED.items():
    try:
        _m = importlib.import_module(_mod)
    except Exception as _exc:
        _problems.append(f"{_mod}.py : introuvable ou erreur ({_exc})")
        continue
    for _n in _names:
        if not hasattr(_m, _n):
            _problems.append(f"{_mod}.py : ancienne version (il manque « {_n} »)")
if _problems:
    st.error("Des fichiers sont à corriger sur GitHub (racine du dépôt) :\n\n- " + "\n- ".join(_problems))
    st.stop()

import calendrier_core as cc
import dixon_coles as dc
import sim_core as sc
from dixon_coles import LEAGUES
from fixtures import load_fixtures

try:
    import mix_core as mc
    import shots_core as sh
    MIX_OK = True
except Exception:      # fichiers mix_core.py / shots_core.py absents : on garde l'ancien moteur
    MIX_OK = False

st.title("📋 Liste du jour")
st.caption(
    "Tous les matchs du jour avec les probabilités 1 / N / 2, le pronostic, le score prévu, sa "
    "« confiance » (sa probabilité) et les 3 scores les plus probables. Les matchs sont regroupés "
    "par niveau de confiance. Une fois le match joué, le vrai score s'affiche : vert = pronostic "
    "juste, rouge = raté."
)

DEFAULT_CODES = ["E0", "SP1", "D1", "I1", "F1"]
T_HIGH, T_MID = 0.14, 0.11          # seuils de confiance du score (test sur 3004 matchs)
MIN_HIST = 10                       # matchs récents minimum par équipe (1 an) pour croire le score
LEVELS = ["Fort", "Moyen", "Faible", "Autres"]
LEVEL_HELP = {"Fort": f"score prévu à {T_HIGH:.0%} ou plus",
              "Moyen": f"score prévu entre {T_MID:.0%} et {T_HIGH:.0%}",
              "Faible": f"score prévu sous {T_MID:.0%}",
              "Autres": f"une équipe a moins de {MIN_HIST} matchs sur l'année (score non fiable) "
                        "ou prévision impossible : on les montre quand même"}
today = pd.Timestamp.today().normalize()


@st.cache_data(ttl=43200, show_spinner=False)
def history(code):
    return dc.load_league(code, n_seasons=4)


@st.cache_data(ttl=43200, show_spinner=False)
def shots(code):
    return sh.load_shots(code, 4)


@st.cache_resource(show_spinner=False)
def model_for(code, cutoff_key, mix=False):
    base = cc.fit_before(history(code), pd.Timestamp(cutoff_key))
    if not (mix and MIX_OK):
        return base
    try:
        return mc.build(code, base, pd.Timestamp(cutoff_key), shots=shots(code))
    except Exception:
        return base


@st.cache_data(ttl=3600, show_spinner=False)
def upcoming():
    return load_fixtures()


def recent_counts(df, day_ts):
    """Nombre de matchs de chaque équipe sur l'année avant le jour demandé."""
    w = df[(df["Date"] >= day_ts - pd.Timedelta(days=365)) & (df["Date"] < day_ts)]
    return pd.concat([w["HomeTeam"], w["AwayTeam"]]).value_counts()


def score_conf(m, score):
    """(probabilité du score prévu, [(score, proba) des 3 plus probables]) d'après la matrice."""
    M = np.asarray(m, dtype=float)
    M = M / M.sum()
    h, a = int(score[0]), int(score[1])
    conf = float(M[h, a]) if h < M.shape[0] and a < M.shape[1] else float("nan")
    idx = np.argsort(M, axis=None)[::-1][:3]
    top3 = []
    for i in idx:
        r, c = divmod(int(i), M.shape[1])
        top3.append((f"{r}-{c}", float(M[r, c])))
    return conf, top3


def level_of(conf, low_hist):
    if low_hist:
        return "Autres"
    if conf is None or np.isnan(conf):
        return "Faible"
    if conf >= T_HIGH:
        return "Fort"
    if conf >= T_MID:
        return "Moyen"
    return "Faible"


with st.form("liste"):
    day = st.date_input("Jour des matchs", value=today.date(), format="DD/MM/YYYY", key="lst_day")
    codes_sel = st.multiselect("Championnats", list(LEAGUES), default=DEFAULT_CODES,
                               format_func=lambda c: LEAGUES[c], key="lst_codes")
    n_sim = st.select_slider("Matchs simulés par rencontre", options=[2000, 5000, 10000, 20000],
                             value=10000, key="lst_n")
    mix = st.checkbox("Moteur amélioré : ajouter les xG simplifiés (tirs)", value=MIX_OK, disabled=not MIX_OK,
                      key="lst_mix",
                      help="Moyenne du modèle actuel et du même modèle appris sur des xG estimés à partir des "
                           "tirs cadrés. Meilleur que l'ancien moteur sur le 1/N/2, le plus/moins de 2,5 buts, "
                           "les deux équipes marquent et le score exact (test sur 7 775 matchs passés). "
                           "Il ne bat pas le marché. Décoche pour revenir à l'ancien moteur.")
    go = st.form_submit_button("Afficher la liste", use_container_width=True)

if go:
    d = day[0] if isinstance(day, (tuple, list)) and day else day
    st.session_state["lst_params"] = (pd.Timestamp(d), tuple(codes_sel), int(n_sim), bool(mix))
elif "lst_params" not in st.session_state or len(st.session_state["lst_params"]) != 4:
    st.session_state["lst_params"] = (today, tuple(DEFAULT_CODES), 10000, MIX_OK)

day_ts, codes, n_sim, use_mix = st.session_state["lst_params"]
st.markdown(f"**{cc.fr_date(day_ts)}**")
if not codes:
    st.info("Choisis au moins un championnat.")
    st.stop()

fixtures_df = upcoming()
rows, failed, no_mix = [], [], []
with st.spinner("Simulation des matchs (le premier chargement peut durer 1 à 2 minutes)..."):
    for code in codes:
        try:
            df = history(code)
            model = model_for(code, str(cc.cutoff_for(df, day_ts).date()), use_mix)
            if use_mix and not getattr(model, "mixed", False):
                no_mix.append(LEAGUES[code])
            cnt = recent_counts(df, day_ts)
            r, _ = cc.collect(code, df, fixtures_df, model, day_ts, day_ts)
            r = list(r)
            # matchs du jour déjà joués et absents de la liste des matchs à venir
            have = {(x["home"], x["away"]) for x in r}
            played_day = df[(df["Date"].dt.normalize() == day_ts)].dropna(subset=["FTHG", "FTAG"])
            for t in played_day.itertuples():
                if (t.HomeTeam, t.AwayTeam) in have:
                    continue
                hg, ag = int(t.FTHG), int(t.FTAG)
                r.append({"ligue": LEAGUES[code], "home": t.HomeTeam, "away": t.AwayTeam,
                          "hg": hg, "ag": ag, "result": 0 if hg > ag else (1 if hg == ag else 2),
                          "odds": None})
            for x in r:
                x["n_min"] = int(min(cnt.get(x["home"], 0), cnt.get(x["away"], 0)))
                x["low_hist"] = x["n_min"] < MIN_HIST
                try:
                    m = model.score_matrix(x["home"], x["away"])
                    x["sim"] = sc.predict_row(m, n=n_sim, seed=42)
                    try:
                        x["conf"], x["top3"] = score_conf(m, x["sim"]["score"])
                    except Exception:
                        x["conf"], x["top3"] = float("nan"), []
                    x["level"] = level_of(x["conf"], x["low_hist"])
                except Exception:
                    x["sim"], x["conf"], x["top3"] = None, float("nan"), []
                    x["level"] = "Autres"
            rows += r
        except Exception as exc:
            failed.append(f"{LEAGUES[code]} ({exc})")

if failed:
    st.caption("Non chargés : " + " ; ".join(failed))
if use_mix and MIX_OK:
    st.caption("Moteur : modèle actuel + xG simplifiés (tirs)."
               + (" Ancien moteur seul pour : " + ", ".join(no_mix) + " (pas de données de tirs)." if no_mix else ""))
else:
    st.caption("Moteur : ancien (buts seulement).")
if not rows:
    st.info("Aucun match ce jour-là pour ces championnats. Les matchs à venir ne couvrent "
            "qu'une à deux semaines, et les coupes ne sont pas dans les fichiers gratuits.")
    st.stop()

CSS = """
<style>
.mrow{display:flex;align-items:center;gap:10px;padding:10px 8px;border-bottom:1px solid rgba(128,128,128,.25)}
.mrow .tm{flex:1 1 40%;min-width:0}
.mrow .lg{font-size:.72rem;opacity:.65}
.mrow .nm{font-weight:600;line-height:1.25;overflow:hidden;text-overflow:ellipsis}
.mrow .pr{flex:0 0 auto;display:flex;gap:8px;font-size:.95rem;opacity:.75}
.mrow .pr b{opacity:1}
.mrow .bd{flex:0 0 auto;text-align:center;min-width:54px}
.mrow .badge{display:inline-block;width:34px;height:34px;line-height:34px;border-radius:50%;
 background:#e6b422;color:#1a1a1a;font-weight:700}
.mrow .badge.ok{background:#22a35a;color:#fff}
.mrow .badge.ko{background:#d64545;color:#fff}
.mrow .sc{font-size:.9rem;margin-top:2px}
.mrow .od{flex:0 0 46px;text-align:right;font-size:.85rem;opacity:.8}
.mrow .sub{font-size:.72rem;opacity:.6;margin-top:2px}
.mrow .sure{color:#22a35a;font-weight:700;opacity:1}
.mrow .mid{color:#c98a00;font-weight:700;opacity:1}
.mrow .warn{color:#d64545;font-weight:700;opacity:1}
</style>
"""
LAB = ("1", "X", "2")
st.markdown(CSS, unsafe_allow_html=True)


def row_html(r):
    s = r["sim"]
    if s is None:
        played0 = r["hg"] is not None
        sc0 = f"{r['hg']}-{r['ag']}" if played0 else "-"
        return (f'<div class="mrow"><div class="tm"><div class="lg">{html.escape(r["ligue"])}</div>'
                f'<div class="nm">{html.escape(r["home"])}</div><div class="nm">{html.escape(r["away"])}</div>'
                f'<div class="sub"><span class="warn">⚠ prévision impossible (équipe inconnue du modèle)</span></div></div>'
                f'<div class="bd"><div class="badge">?</div><div class="sc">{sc0}</div></div></div>')
    p = [int(round(v * 100)) for v in s["p"]]
    pick = s["pick"]
    pr = "".join(f"<b>{v}</b>" if k == pick else f"<span>{v}</span>" for k, v in enumerate(p))
    played = r["hg"] is not None
    if played:
        cls = "ok" if r["result"] == pick else "ko"
        score = f"{r['hg']}-{r['ag']}"
        sub = f"prévu {s['score'][0]}-{s['score'][1]}"
    else:
        cls = ""
        score = f"{s['score'][0]}-{s['score'][1]}"
        sub = ""
    odds = r.get("odds")
    od = f"{odds[pick]:.2f}" if odds else "-"
    extra = f"+2,5 : {s['p_o25']:.0%} · GG : {s['p_gg']:.0%}"
    if r["low_hist"]:
        conf_txt = f'<span class="warn">⚠ peu de données ({r["n_min"]} matchs) : score non fiable</span>'
        top3_txt = ""
    else:
        if not np.isnan(r["conf"]):
            star = {"Fort": "★ ", "Moyen": "☆ ", "Faible": ""}[r["level"]]
            cl = {"Fort": "sure", "Moyen": "mid", "Faible": ""}[r["level"]]
            conf_txt = f'<span class="{cl}">{star}score {r["conf"]:.0%}</span>'
        else:
            conf_txt = ""
        top3 = " · ".join(f"{sc_} ({pp:.0%})" for sc_, pp in r["top3"])
        top3_txt = f"top 3 : {top3}" if top3 else ""
    return (
        f'<div class="mrow"><div class="tm"><div class="lg">{html.escape(r["ligue"])}</div>'
        f'<div class="nm">{html.escape(r["home"])}</div><div class="nm">{html.escape(r["away"])}</div>'
        f'<div class="sub">{extra}</div>'
        f'<div class="sub">{conf_txt} {html.escape(top3_txt)}</div></div>'
        f'<div class="pr">{pr}</div>'
        f'<div class="bd"><div class="badge {cls}">{LAB[pick]}</div>'
        f'<div class="sc">{score}</div><div class="sub">{sub}</div></div>'
        f'<div class="od">{od}</div></div>'
    )


def is_played(r):
    return r["hg"] is not None


def exact_ok(r):
    return is_played(r) and r["sim"] is not None and (int(r["hg"]), int(r["ag"])) == (int(r["sim"]["score"][0]), int(r["sim"]["score"][1]))


def top3_ok(r):
    return is_played(r) and r["sim"] is not None and f"{int(r['hg'])}-{int(r['ag'])}" in [s_ for s_, _ in r["top3"]]


def res_ok(r):
    return is_played(r) and r["sim"] is not None and r["result"] == r["sim"]["pick"]


# ---------------------------------------------------------------- filtres
st.subheader("Filtres")
f1, f2 = st.columns(2)
statut = f1.radio("Afficher", ["Tous", "À venir", "Joués"], horizontal=True, key="lst_statut")
ordre = f2.radio("Ordre", ["Par niveau de confiance", "Par championnat"], horizontal=True,
                 key="lst_ordre2")
niveaux = st.multiselect("Niveaux de confiance à garder", LEVELS, default=LEVELS,
                         key="lst_niv2")
with st.expander("Filtres avancés"):
    fav_min = st.slider("Probabilité du favori au moins (%)", 0, 80, 0, key="lst_fav")
    o25_min = st.slider("Probabilité de +2,5 buts au moins (%)", 0, 90, 0, key="lst_o25")
    gg_min = st.slider("Probabilité de GG au moins (%)", 0, 90, 0, key="lst_gg")
    ligues_dispo = sorted({r["ligue"] for r in rows})
    ligues_sel = st.multiselect("Seulement ces championnats", ligues_dispo, default=ligues_dispo,
                                key="lst_lig")

def passes_adv(r):
    if not (fav_min or o25_min or gg_min):
        return True
    if r["sim"] is None:
        return False
    return (max(r["sim"]["p"]) * 100 >= fav_min and r["sim"]["p_o25"] * 100 >= o25_min
            and r["sim"]["p_gg"] * 100 >= gg_min)


shown = [r for r in rows
         if (statut == "Tous" or (statut == "Joués") == is_played(r))
         and r["level"] in niveaux and passes_adv(r) and r["ligue"] in ligues_sel]

n_low = sum(1 for r in rows if r["level"] == "Autres")
if n_low:
    st.caption(f"{n_low} match(s) dans « Autres » : une équipe a moins de {MIN_HIST} matchs sur l'année "
               "(souvent promue ou relégué) ou la prévision est impossible. Le modèle peut y donner des "
               "probabilités de score absurdes : ne te fie pas à leur score exact.")

# ---------------------------------------------------------------- bilan des matchs joués
played = [r for r in rows if is_played(r)]
if played:
    st.subheader("Bilan des matchs joués")
    bil = []
    for lv in LEVELS:
        sub_ = [r for r in played if r["level"] == lv]
        if not sub_:
            continue
        n = len(sub_)
        bil.append({"Niveau": f"{lv} ({LEVEL_HELP[lv]})", "Matchs": n,
                    "1/N/2 justes": f"{sum(res_ok(r) for r in sub_)}/{n}",
                    "Scores exacts": f"{sum(exact_ok(r) for r in sub_)}/{n}",
                    "Vrai score dans le top 3": f"{sum(top3_ok(r) for r in sub_)}/{n}"})
    n = len(played)
    bil.append({"Niveau": "Tous", "Matchs": n,
                "1/N/2 justes": f"{sum(res_ok(r) for r in played)}/{n}",
                "Scores exacts": f"{sum(exact_ok(r) for r in played)}/{n}",
                "Vrai score dans le top 3": f"{sum(top3_ok(r) for r in played)}/{n}"})
    st.dataframe(pd.DataFrame(bil), hide_index=True, use_container_width=True)
    st.caption("Repères du test sur 3004 matchs passés : score exact environ 11 % (14 % pour les matchs "
               "les plus sûrs), vrai score dans le top 3 environ 31 %, 1/N/2 juste environ 50 %. "
               "Sur une seule journée, ces chiffres bougent beaucoup : ne conclus rien avant 100 matchs "
               "ou plus par niveau.")

# ---------------------------------------------------------------- liste
if not shown:
    st.info("Aucun match à afficher avec ces réglages.")
elif ordre == "Par niveau de confiance":
    for lv in LEVELS:
        grp = [r for r in shown if r["level"] == lv]
        if not grp:
            continue
        grp.sort(key=lambda r: -(r["conf"] if not np.isnan(r["conf"]) else -1))
        st.markdown(f"### Niveau {lv} · {len(grp)} match(s)")
        st.caption(LEVEL_HELP[lv])
        st.markdown("".join(row_html(r) for r in grp), unsafe_allow_html=True)
else:
    shown.sort(key=lambda r: (r["ligue"], r["home"]))
    st.markdown("".join(row_html(r) for r in shown), unsafe_allow_html=True)

# ---------------------------------------------------------------- export
st.divider()
export = []
for r in rows:
    s = r["sim"]
    if s is None:
        export.append({"date": str(day_ts.date()), "ligue": r["ligue"], "domicile": r["home"],
                       "exterieur": r["away"], "niveau": "Autres", "matchs_recents_min": r["n_min"],
                       "buts_dom": int(r["hg"]) if is_played(r) else None,
                       "buts_ext": int(r["ag"]) if is_played(r) else None})
        continue
    export.append({
        "date": str(day_ts.date()), "ligue": r["ligue"], "domicile": r["home"], "exterieur": r["away"],
        "p1": round(float(s["p"][0]), 4), "pN": round(float(s["p"][1]), 4), "p2": round(float(s["p"][2]), 4),
        "pronostic": LAB[s["pick"]], "score_prevu": f"{s['score'][0]}-{s['score'][1]}",
        "confiance_score": None if np.isnan(r["conf"]) else round(r["conf"], 4),
        "niveau": r["level"], "matchs_recents_min": r["n_min"],
        "top3": " | ".join(f"{a} ({b:.3f})" for a, b in r["top3"]),
        "p_plus25": round(float(s["p_o25"]), 4), "p_gg": round(float(s["p_gg"]), 4),
        "buts_dom": int(r["hg"]) if is_played(r) else None,
        "buts_ext": int(r["ag"]) if is_played(r) else None,
        "pronostic_juste": int(res_ok(r)) if is_played(r) else None,
        "score_exact": int(exact_ok(r)) if is_played(r) else None,
        "top3_juste": int(top3_ok(r)) if is_played(r) else None,
    })
csv_bytes = pd.DataFrame(export).to_csv(index=False).encode("utf-8")
st.download_button("Télécharger la liste (CSV)", data=csv_bytes,
                   file_name=f"liste_du_jour_{day_ts:%Y-%m-%d}.csv", mime="text/csv",
                   use_container_width=True, key="lst_csv")
st.caption("Le CSV contient tous les matchs du jour (sans tenir compte des filtres), avec les vrais "
           "scores quand ils sont connus. Garde un fichier par jour : réunis, ils permettent de "
           "vérifier les niveaux sur beaucoup de matchs.")

st.caption("Colonnes : probabilités en % de 1 (domicile), X (nul) et 2 (extérieur), la plus haute en gras ; "
           "pronostic et score prévu (le score le plus fréquent compatible avec le pronostic) ; "
           "cote du marché pour ce pronostic si elle est disponible. « score 14 % » = probabilité du "
           "score prévu selon le modèle ; ★ = niveau fort, ☆ = niveau moyen. "
           "Un modèle statistique qui ne bat pas le marché : ce n'est pas un conseil de pari.")
