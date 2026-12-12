import re
import numpy as np
import pandas as pd
import streamlit as st
from datetime import datetime, timezone
from scipy.optimize import minimize
from scipy.stats import poisson

st.set_page_config(page_title="Matchs du jour", layout="centered")
st.title("📅 Matchs du jour + pronostics")

URL_FIX = "https://www.football-data.co.uk/fixtures.csv"
URL_HIST = "https://www.football-data.co.uk/mmz4281/{s}/{c}.csv"

LIGUES = {
    "E0": "🏴 Premier League", "E1": "🏴 Championship",
    "E2": "🏴 League One", "E3": "🏴 League Two",
    "SC0": "🏴 Écosse Premiership", "D1": "🇩🇪 Bundesliga",
    "D2": "🇩🇪 Bundesliga 2", "I1": "🇮🇹 Serie A",
    "I2": "🇮🇹 Serie B", "SP1": "🇪🇸 La Liga",
    "SP2": "🇪🇸 La Liga 2", "F1": "🇫🇷 Ligue 1",
    "F2": "🇫🇷 Ligue 2", "N1": "🇳🇱 Eredivisie",
    "B1": "🇧🇪 Pro League", "P1": "🇵🇹 Liga Portugal",
    "T1": "🇹🇷 Süper Lig", "G1": "🇬🇷 Super League",
}

XI = 0.0019   # décroissance temporelle (demi-vie ~1 an)
REG = 0.3     # régularisation ridge
MAXG = 8


# ---------- données ----------
def lire_csv(url):
    df = pd.read_csv(url, encoding="latin-1", on_bad_lines="skip")
    # supprime BOM et caractères invisibles dans les noms de colonnes
    df.columns = [re.sub(r"[^A-Za-z0-9_<>.]", "", str(c)) for c in df.columns]
    return df


def saisons(n=3):
    t = datetime.now(timezone.utc)
    y = t.year if t.month >= 8 else t.year - 1
    return [f"{(y - k) % 100:02d}{(y - k + 1) % 100:02d}" for k in range(n)]


@st.cache_data(ttl=21600, show_spinner=False)
def historique(code):
    frames = []
    for s in saisons():
        try:
            d = lire_csv(URL_HIST.format(s=s, c=code))
            frames.append(d[["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG"]].dropna())
        except Exception:
            pass
    if not frames:
        return None
    df = pd.concat(frames)
    df["Date"] = pd.to_datetime(df["Date"], dayfirst=True, errors="coerce")
    return df.dropna().sort_values("Date").reset_index(drop=True)


@st.cache_data(ttl=1800, show_spinner=False)
def charger_fixtures():
    df = lire_csv(URL_FIX)
    if "Div" not in df.columns:
        raise ValueError(f"Colonne Div absente. Colonnes reçues : {list(df.columns)[:12]}")
    df = df.dropna(subset=["Div", "HomeTeam", "AwayTeam", "Date"])
    df["Date"] = pd.to_datetime(df["Date"], dayfirst=True, errors="coerce")
    return df.dropna(subset=["Date"])


# ---------- modèle Dixon-Coles ----------
def tau(x, y, lh, la, rho):
    t = np.ones_like(lh)
    t = np.where((x == 0) & (y == 0), 1 - lh * la * rho, t)
    t = np.where((x == 0) & (y == 1), 1 + lh * rho, t)
    t = np.where((x == 1) & (y == 0), 1 + la * rho, t)
    t = np.where((x == 1) & (y == 1), 1 - rho, t)
    return t


@st.cache_resource(ttl=21600, show_spinner=False)
def modele(code):
    df = historique(code)
    if df is None or len(df) < 100:
        return None
    equipes = sorted(set(df.HomeTeam) | set(df.AwayTeam))
    idx = {t: i for i, t in enumerate(equipes)}
    n = len(equipes)
    h = df.HomeTeam.map(idx).values
    a = df.AwayTeam.map(idx).values
    yh = df.FTHG.values.astype(float)
    ya = df.FTAG.values.astype(float)
    w = np.exp(-XI * (df.Date.max() - df.Date).dt.days.values)

    def f(p):
        att, de = p[:n], p[n:2 * n]
        home, mu = p[2 * n], p[2 * n + 1]
        lh = np.exp(mu + home + att[h] - de[a])
        la = np.exp(mu + att[a] - de[h])
        ll = np.sum(w * (yh * np.log(lh) - lh + ya * np.log(la) - la))
        pen = REG * (np.sum(att ** 2) + np.sum(de ** 2))
        rh, ra = w * (yh - lh), w * (ya - la)
        g_att = np.bincount(h, rh, n) + np.bincount(a, ra, n) - 2 * REG * att
        g_de = -np.bincount(a, rh, n) - np.bincount(h, ra, n) - 2 * REG * de
        grad = -np.concatenate([g_att, g_de, [rh.sum(), rh.sum() + ra.sum()]])
        return -(ll - pen), grad

    p0 = np.zeros(2 * n + 2)
    p0[2 * n + 1] = np.log(max(yh.mean(), 0.5))
    res = minimize(f, p0, jac=True, method="L-BFGS-B")
    p = res.x
    att, de, home, mu = p[:n], p[n:2 * n], p[2 * n], p[2 * n + 1]

    lh = np.exp(mu + home + att[h] - de[a])
    la = np.exp(mu + att[a] - de[h])
    best, best_ll = 0.0, -1e18
    for rho in np.linspace(-0.25, 0.10, 36):
        t = tau(yh, ya, lh, la, rho)
        if (t <= 0).any():
            continue
        ll = np.sum(w * np.log(t))
        if ll > best_ll:
            best, best_ll = rho, ll
    return dict(idx=idx, att=att, de=de, home=home, mu=mu, rho=best)


def predire(m, dom, ext):
    inconnu = []
    ai, di = m["idx"].get(dom), m["idx"].get(ext)
    if ai is None:
        inconnu.append(dom)
    if di is None:
        inconnu.append(ext)
    att_h = m["att"][ai] if ai is not None else 0.0
    def_h = m["de"][ai] if ai is not None else 0.0
    att_a = m["att"][di] if di is not None else 0.0
    def_a = m["de"][di] if di is not None else 0.0

    lh = np.exp(m["mu"] + m["home"] + att_h - def_a)
    la = np.exp(m["mu"] + att_a - def_h)
    g = np.arange(MAXG + 1)
    M = np.outer(poisson.pmf(g, lh), poisson.pmf(g, la))
    r = m["rho"]
    M[0, 0] *= 1 - lh * la * r
    M[0, 1] *= 1 + lh * r
    M[1, 0] *= 1 + la * r
    M[1, 1] *= 1 - r
    M /= M.sum()

    p1 = np.tril(M, -1).sum()
    px = np.trace(M)
    p2 = np.triu(M, 1).sum()
    tot = np.add.outer(g, g)
    over25 = M[tot >= 3].sum()
    btts = M[1:, 1:].sum()
    flat = [(M[i, j], i, j) for i in range(MAXG + 1) for j in range(MAXG + 1)]
    top = sorted(flat, reverse=True)[:3]
    return dict(lh=lh, la=la, p1=p1, px=px, p2=p2, over25=over25,
                btts=btts, top=top, inconnu=inconnu)


# ---------- interface ----------
try:
    fix = charger_fixtures()
except Exception as e:
    st.error(f"Impossible de charger les matchs : {e}")
    st.stop()

aujourdhui = datetime.now(timezone.utc).date()
dates_dispo = sorted(d for d in fix["Date"].dt.date.unique() if d >= aujourdhui)
defaut = aujourdhui if aujourdhui in dates_dispo else (dates_dispo[0] if dates_dispo else aujourdhui)
choix = st.date_input("Jour", value=defaut)

jour = fix[(fix["Date"].dt.date == choix) & (fix["Div"].isin(LIGUES))].copy()
if jour.empty:
    st.warning(f"Aucun match le {choix:%d/%m/%Y} dans les 18 championnats.")
    if dates_dispo:
        st.info("Dates avec matchs : " + ", ".join(f"{d:%d/%m}" for d in dates_dispo[:8]))
    st.stop()

if "Time" not in jour.columns:
    jour["Time"] = ""
jour["Time"] = jour["Time"].fillna("")

st.subheader(f"{len(jour)} matchs · {jour['Div'].nunique()}/18 championnats")

for code, nom in LIGUES.items():
    sous = jour[jour["Div"] == code].sort_values("Time")
    if sous.empty:
        continue
    with st.spinner(f"Calcul {nom}…"):
        m = modele(code)
    with st.expander(f"{nom} ({len(sous)})", expanded=True):
        if m is None:
            st.write("Historique insuffisant pour cette ligue.")
            continue
        for _, x in sous.iterrows():
            r = predire(m, x["HomeTeam"], x["AwayTeam"])
            heure = f"{x['Time']} · " if x["Time"] else ""
            st.markdown(f"**{heure}{x['HomeTeam']} vs {x['AwayTeam']}**")
            scores = "  |  ".join(f"**{i}-{j}** {p:.0%}" for p, i, j in r["top"])
            st.write(f"🎯 {scores}")
            st.write(
                f"1 **{r['p1']:.0%}** · N **{r['px']:.0%}** · 2 **{r['p2']:.0%}**  \n"
                f"+2,5 buts **{r['over25']:.0%}** · BTTS **{r['btts']:.0%}** · "
                f"xG {r['lh']:.2f}-{r['la']:.2f}"
            )
            if r["inconnu"]:
                st.caption("⚠️ Sans historique : " + ", ".join(r["inconnu"]) + " (valeurs moyennes)")
            st.divider()

st.caption("Analyse statistique, pas un conseil de pari. Le modèle reste moins précis que le marché.")
