"""Local maintenance page, dispatched by the existing Streamlit navigation."""

import streamlit as st

try:
    from ui.components.maintenance import render_maintenance
except ModuleNotFoundError:
    st.error("Installez les dépendances locales avec `pip install -e '.[orchestration]'`.")
else:
    render_maintenance()
