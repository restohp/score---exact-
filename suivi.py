#!/usr/bin/env python3
"""
suivi.py - Suivi de prédictions football vs marché (cotes de clôture).

Commandes :
  python suivi.py add --date 2026-12-03 --league SP1 --home "Real Sociedad" \
        --away "Real Madrid" --source modele --probs 0.20 0.25 0.55
  python suivi.py add --date 2026-12-03 --league SP1 --home "Real Sociedad" \
        --away "Real Madrid" --source betscore_free --pick 2
  python suivi.py import fichier.csv
  python suivi.py update
  python suivi.py pending
  python suivi.py report [--league SP1] [--source modele]

CSV d'import (en-tête obligatoire) :
  date,league,home,away,source,pick,ph,pd,pa
  (pick = 1/X/2 ou H/D/A ; ph,pd,pa optionnels si pick fourni)

Codes ligues : E0 E1 SP1 D1 I1 F1 N1 P1 B1 T1 G1 SC0
               ROU AUT DNK SWE NOR POL SWZ BRA ARG USA MEX JPN CHN FIN IRL
"""
import argparse
import csv
import io
import math
import sqlite3
import unicodedata
import urllib.request
from collections import Counter, defaultdict
from datetime import date, datetime, timedelta
from difflib import SequenceMatcher

DB = "suivi.db"
NEW_LEAGUES = {"ROU", "AUT", "DNK", "SWE", "NOR", "POL", "SWZ", "BRA",
               "ARG", "USA", "MEX", "JPN", "CHN", "FIN", "IRL"}
# (nom affiché, colonnes H/D/A) dans l'ordre de préférence
ODDS_COLS = [
    ("Pinnacle clôture", ("PSCH", "PSCD", "PSCA")),
    ("Moyenne clôture", ("AvgCH", "AvgCD", "AvgCA")),
    ("Bet365 clôture", ("B365CH", "B365CD", "B365CA")),
    ("Pinnacle ouverture", ("PH", "PD", "PA")),
    ("Moyenne ouverture", ("AvgH", "AvgD", "AvgA")),
]
PICK_MAP = {"1": "H", "X": "D", "2": "A", "H": "H", "D": "D", "A": "A"}
OUTCOMES = ["H", "D", "A"]


# ------------------------------------------------------------------ base
def conn():
    c = sqlite3.connect(DB)
    c.row_factory = sqlite3.Row
    c.execute("""CREATE TABLE IF NOT EXISTS preds(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        match_date TEXT, league TEXT, home TEXT, away TEXT, source TEXT,
        pick TEXT, ph REAL, pd REAL, pa REAL,
        result TEXT, qh REAL, qd REAL, qa REAL, created TEXT,
        UNIQUE(match_date, home, away, source))""")
    return c


def log_prediction(match_date, league, home, away, source,
                   probs=None, pick=None):
    """À appeler depuis ton appli Streamlit.
    probs = (p_home, p_draw, p_away) ou None ; pick = '1'/'X'/'2' ou None.
    Retourne True si enregistré, False si déjà présent (on garde la première)."""
    d = parse_date(str(match_date))
    if not d:
        raise ValueError("Date invalide, utilise AAAA-MM-JJ")
    match_date = d.isoformat()

    ph = pd_ = pa = None
    if probs:
        s = sum(probs)
        ph, pd_, pa = [p / s for p in probs]
        if not pick:
            pick = OUTCOMES[[ph, pd_, pa].index(max(ph, pd_, pa))]
    if not pick:
        raise ValueError("Il faut probs ou pick")
    pick = PICK_MAP[str(pick).upper()]

    c = conn()
    cur = c.execute("""INSERT OR IGNORE INTO preds
        (match_date, league, home, away, source, pick, ph, pd, pa, created)
        VALUES (?,?,?,?,?,?,?,?,?,?)""",
                    (match_date, league.upper(), home, away, source,
                     pick, ph, pd_, pa,
                     datetime.now().isoformat(timespec="seconds")))
    added = cur.rowcount > 0
    c.commit()
    c.close()
    return added


# ------------------------------------------------------------ utilitaires
def norm(s):
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()
    s = s.lower().replace(".", " ").replace("-", " ")
    drop = {"fc", "cf", "afc", "cd", "ud", "sc", "ac", "as", "sv", "1."}
    return " ".join(w for w in s.split() if w not in drop)


def sim(a, b):
    a, b = norm(a), norm(b)
    if not a or not b:
        return 0.0
    if a in b or b in a:
        return 0.9
    return SequenceMatcher(None, a, b).ratio()


def fnum(x):
    try:
        v = float(x)
        return None if math.isnan(v) else v
    except (TypeError, ValueError):
        return None


def parse_date(s):
    for f in ("%d/%m/%Y", "%d/%m/%y", "%Y-%m-%d"):
        try:
            return datetime.strptime(s.strip(), f).date()
        except ValueError:
            pass
    return None


def current_season():
    t = date.today()
    y = t.year if t.month >= 7 else t.year - 1
    return f"{str(y)[2:]}{str(y + 1)[2:]}"


def implied(o):
    inv = [1 / x for x in o]
    s = sum(inv)
    return [i / s for i in inv]


def fetch_league(code, season):
    if code in NEW_LEAGUES:
        url = f"https://www.football-data.co.uk/new/{code}.csv"
        hk, ak, rk = "Home", "Away", "Res"
    else:
        url = f"https://www.football-data.co.uk/mmz4281/{season}/{code}.csv"
        hk, ak, rk = "HomeTeam", "AwayTeam", "FTR"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    raw = urllib.request.urlopen(req, timeout=30).read()
    text = raw.decode("utf-8-sig", errors="replace")
    out = []
    for r in csv.DictReader(io.StringIO(text)):
        d = parse_date(r.get("Date", ""))
        res = (r.get(rk) or "").strip()
        if not d or res not in OUTCOMES:
            continue
        q, qsrc = None, None
        for label, cols in ODDS_COLS:
            vals = [fnum(r.get(k)) for k in cols]
            if all(v and v > 1 for v in vals):
                q, qsrc = implied(vals), label
                break
        out.append({"date": d, "home": r.get(hk, ""), "away": r.get(ak, ""),
                    "res": res, "q": q, "qsrc": qsrc})
    return out


# ---------------------------------------------------------------- commandes
def cmd_add(a):
    probs = tuple(a.probs) if a.probs else None
    if log_prediction(a.date, a.league, a.home, a.away, a.source,
                      probs, a.pick):
        print("OK enregistré.")
    else:
        print("Déjà enregistré pour ce match et cette source (inchangé).")


def cmd_import(a):
    n = skipped = 0
    with open(a.file, newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            probs = None
            if r.get("ph") and r.get("pd") and r.get("pa"):
                probs = (float(r["ph"]), float(r["pd"]), float(r["pa"]))
            if log_prediction(r["date"], r["league"], r["home"], r["away"],
                              r["source"], probs, r.get("pick") or None):
                n += 1
            else:
                skipped += 1
    print(f"{n} prédictions importées, {skipped} déjà présentes (ignorées).")


def cmd_pending(a):
    c = conn()
    rows = c.execute("""SELECT match_date, league, home, away, source, pick
        FROM preds WHERE result IS NULL ORDER BY match_date""").fetchall()
    for r in rows:
        print(f"{r['match_date']} {r['league']:4} {r['home']} - {r['away']} "
              f"[{r['source']}] pick={r['pick']}")
    print(f"{len(rows)} en attente.")


def cmd_update(a):
    season = a.season or current_season()
    c = conn()
    rows = c.execute("""SELECT * FROM preds WHERE result IS NULL
                        AND match_date <= ?""", (str(date.today()),)).fetchall()
    by_league = defaultdict(list)
    for r in rows:
        by_league[r["league"]].append(r)
    filled = missed = 0
    sources_cotes = Counter()
    for code, preds in by_league.items():
        try:
            data = fetch_league(code, season)
        except Exception as e:
            print(f"[{code}] téléchargement impossible : {e}")
            continue
        idx = defaultdict(list)
        for m in data:
            idx[m["date"]].append(m)
        for p in preds:
            d0 = parse_date(p["match_date"])
            cands = []
            for dd in (0, -1, 1):
                cands += idx.get(d0 + timedelta(days=dd), [])
            best, score = None, 0
            for m in cands:
                s = (sim(p["home"], m["home"]) + sim(p["away"], m["away"])) / 2
                if s > score:
                    best, score = m, s
            if best and score >= 0.6:
                q = best["q"] or (None, None, None)
                c.execute("""UPDATE preds SET result=?, qh=?, qd=?, qa=?
                             WHERE id=?""", (best["res"], *q, p["id"]))
                sources_cotes[best["qsrc"] or "aucune cote"] += 1
                filled += 1
            else:
                missed += 1
    c.commit()
    print(f"{filled} résultats mis à jour, {missed} pas encore trouvés "
          f"(match non joué ou nom d'équipe différent).")
    if sources_cotes:
        detail = ", ".join(f"{k}: {v}" for k, v in sources_cotes.items())
        print(f"Cotes utilisées -> {detail}")
        if set(sources_cotes) - {"Pinnacle clôture"}:
            print("Attention : certaines cotes ne sont pas Pinnacle clôture, "
                  "la comparaison au marché est moins propre.")


def brier(p, res):
    return sum((p[i] - (1.0 if OUTCOMES[i] == res else 0.0)) ** 2
               for i in range(3))


def logloss(p, res):
    return -math.log(max(p[OUTCOMES.index(res)], 1e-12))


def cmd_report(a):
    c = conn()
    q = "SELECT * FROM preds WHERE result IS NOT NULL"
    args = []
    if a.league:
        q += " AND league=?"
        args.append(a.league.upper())
    if a.source:
        q += " AND source=?"
        args.append(a.source)
    rows = c.execute(q, args).fetchall()
    if not rows:
        print("Aucun résultat disponible. Lance d'abord : python suivi.py update")
        return
    by_src = defaultdict(list)
    for r in rows:
        by_src[r["source"]].append(r)

    print(f"{'source':18}{'n':>5}{'acc%':>7}{'Brier':>8}{'LogL':>8}"
          f"{'| marché Brier':>15}{'LogL':>8}{'Δ Brier':>9}")
    print("-" * 78)
    for src, rs in sorted(by_src.items()):
        acc = 100 * sum(r["pick"] == r["result"] for r in rs) / len(rs)
        pr = [r for r in rs if r["ph"] is not None]
        bs = ll = mb = ml = bs_same = None
        if pr:
            bs = sum(brier((r["ph"], r["pd"], r["pa"]), r["result"])
                     for r in pr) / len(pr)
            ll = sum(logloss((r["ph"], r["pd"], r["pa"]), r["result"])
                     for r in pr) / len(pr)
            both = [r for r in pr if r["qh"] is not None]
            if both:
                mb = sum(brier((r["qh"], r["qd"], r["qa"]), r["result"])
                         for r in both) / len(both)
                ml = sum(logloss((r["qh"], r["qd"], r["qa"]), r["result"])
                         for r in both) / len(both)
                bs_same = sum(brier((r["ph"], r["pd"], r["pa"]), r["result"])
                              for r in both) / len(both)
        f = lambda v: f"{v:.4f}" if v is not None else "  -   "
        delta = (f"{bs_same - mb:+.4f}"
                 if (bs_same is not None and mb is not None) else "  -   ")
        print(f"{src:18}{len(rs):>5}{acc:>7.1f}{f(bs):>8}{f(ll):>8}"
              f"{f(mb):>15}{f(ml):>8}{delta:>9}")
    print("\nΔ Brier < 0 : la source bat le marché sur les mêmes matchs ;"
          " > 0 : le marché fait mieux.")
    print("Les sources avec seulement un pick (sans probas) n'ont que la"
          " précision. Attention : n < 100 matchs = résultats peu fiables.")

    print("\nPar ligue (toutes sources avec probas) :")
    byl = defaultdict(list)
    for r in rows:
        if r["ph"] is not None:
            byl[r["league"]].append(r)
    for lg, rs in sorted(byl.items()):
        bs = sum(brier((r["ph"], r["pd"], r["pa"]), r["result"])
                 for r in rs) / len(rs)
        print(f"  {lg:5} n={len(rs):4}  Brier={bs:.4f}")


def main():
    ap = argparse.ArgumentParser(description="Suivi de prédictions foot")
    sp = ap.add_subparsers(dest="cmd", required=True)

    a = sp.add_parser("add")
    a.add_argument("--date", required=True)
    a.add_argument("--league", required=True)
    a.add_argument("--home", required=True)
    a.add_argument("--away", required=True)
    a.add_argument("--source", required=True)
    a.add_argument("--probs", nargs=3, type=float, metavar=("PH", "PD", "PA"))
    a.add_argument("--pick")
    a.set_defaults(f=cmd_add)

    i = sp.add_parser("import")
    i.add_argument("file")
    i.set_defaults(f=cmd_import)

    u = sp.add_parser("update")
    u.add_argument("--season", help="ex: 2627 (auto par défaut)")
    u.set_defaults(f=cmd_update)

    p = sp.add_parser("pending")
    p.set_defaults(f=cmd_pending)

    r = sp.add_parser("report")
    r.add_argument("--league")
    r.add_argument("--source")
    r.set_defaults(f=cmd_report)

    args = ap.parse_args()
    args.f(args)


if __name__ == "__main__":
    main()
