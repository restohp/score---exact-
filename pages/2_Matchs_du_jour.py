import streamlit as st
import pandas as pd
from datetime import datetime, timedelta, timezone

st.set_page_config(page_title="Matchs du jour", layout="centered")
st.title("📅 Matchs du jour")

URL = "https://www.football-data.co.uk/fixtures.csv"

LIGUES = {
    "E0": "🏴 Premier League",
    "E1": "🏴 Championship",
    "E2": "🏴 League One",
    "E3": "🏴 League Two",
    "SC0": "🏴 Écosse Premiership",
    "D1": "🇩🇪 Bundesliga",
    "D2": "🇩🇪 Bundesliga 2",
    "I1": "🇮🇹 Serie A",
    "I2": "🇮🇹 Serie B",
    "SP1": "🇪🇸 La Liga",
    "SP2": "🇪🇸 La Liga 2",
    "F1": "🇫🇷 Ligue 1",
    "F2": "🇫🇷 Ligue 2",
    "N1": "🇳🇱 Eredivisie",
    "B1": "🇧🇪 Pro League",
    "P1": "🇵🇹 Liga Portugal",
    "T1": "🇹🇷 Süper Lig",
    "G1": "🇬🇷 Super League",
}

@st.cache_data(ttl=1800)
def charger():
    df = pd.read_csv(URL, encoding="latin-1", on_bad_lines="skip")
    df = df.dropna(subset=["Div", "HomeTeam", "AwayTeam", "Date"])
    df["Date"] = pd.to_datetime(df["Date"], dayfirst=True, errors="coerce")
    return df.dropna(subset=["Date"])

try:
    df = charger()
except Exception as e:
    st.error(f"Impossible de charger les matchs : {e}")
    st.stop()

aujourdhui = datetime.now(timezone.utc).date()  # Abidjan = UTC
dates_dispo = sorted(df["Date"].dt.date.unique())

col1, col2 = st.columns(2)
choix = col1.date_input("Jour", value=aujourdhui)
col2.write("")
if col2.button("Prochain jour avec matchs", use_container_width=True):
    futurs = [d for d in dates_dispo if d >= aujourdhui]
    if futurs:
        choix = futurs[0]

jour = df[(df["Date"].dt.date == choix) & (df["Div"].isin(LIGUES))].copy()

if jour.empty:
    st.warning(
        f"Aucun match le {choix:%d/%m/%Y} dans les 18 championnats. "
        "Le fichier ne contient que les prochains matchs publiés."
    )
    futurs = [d for d in dates_dispo if d >= aujourdhui]
    if futurs:
        st.info(f"Prochaine date avec matchs : {futurs[0]:%d/%m/%Y}")
    st.stop()

if "Time" not in jour.columns:
    jour["Time"] = ""
jour["Time"] = jour["Time"].fillna("")

st.subheader(f"{len(jour)} matchs · {jour['Div'].nunique()}/18 championnats")

for code, nom in LIGUES.items():
    sous = jour[jour["Div"] == code].sort_values("Time")
    if sous.empty:
        continue
    with st.expander(f"{nom} ({len(sous)})", expanded=True):
        for _, m in sous.iterrows():
            heure = f"{m['Time']}  " if m["Time"] else ""
            st.write(f"**{heure}{m['HomeTeam']}** vs **{m['AwayTeam']}**")

with st.expander("Championnats sans match ce jour-là"):
    absents = [n for c, n in LIGUES.items() if c not in set(jour["Div"])]
    st.write(", ".join(absents) if absents else "Aucun, les 18 jouent.")
