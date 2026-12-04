import pandas as pd
import streamlit as st

from fixtures import load_fixtures

st.set_page_config(page_title="Diag calendrier", page_icon="🔧", layout="wide")
st.title("🔧 Diagnostic du calendrier")

if st.button("Charger le calendrier", type="primary", use_container_width=True):
    try:
        fx = load_fixtures()
    except Exception as exc:
        st.error(f"load_fixtures() a échoué : {exc}")
        st.stop()
    st.session_state["diag_fx"] = fx

fx = st.session_state.get("diag_fx")
if fx is not None:
    st.write(f"Type : {type(fx).__name__}")
    if isinstance(fx, pd.DataFrame):
        st.metric("Lignes", len(fx))
        st.write("Colonnes :", list(fx.columns))
        dcol = next((c for c in fx.columns if str(c).lower() in ("date", "kickoff", "datetime")), None)
        if dcol is not None:
            d = pd.to_datetime(fx[dcol], errors="coerce", dayfirst=True)
            st.write(f"Dates : du {d.min()} au {d.max()} ({int(d.isna().sum())} illisibles)")
            st.write("Matchs par jour :")
            st.dataframe(d.dt.date.value_counts().sort_index().rename("matchs"),
                         use_container_width=True)
        st.write("Aperçu :")
        st.dataframe(fx.head(30), use_container_width=True)
    else:
        st.write(fx if not hasattr(fx, "__len__") or len(fx) < 50 else list(fx)[:50])
