import streamlit as st
from src.data.db import init_db
from src.viz.overview_page import render_overview
from src.viz.dashboard import (render_sidebar, process_and_display_analysis, render_history,
                               render_user_corner, handle_strava_callback)
from src.viz.training_page import render_training_page
from src.viz.references_page import render_references
from src.viz import theme
from src.viz.gallery import render_gallery
from src.i18n import t

# Initialize Database
init_db()

# Page Config
st.set_page_config(page_title="BikeTools Analyzer", page_icon="🚴", layout="wide")
theme.apply_look()
from src.i18n import session as i18n_session
i18n_session.init_session()
theme.page_header("v1.4")

# On a shared server nobody gets past here without signing in
from src import serverconf
signed_in = None
if serverconf.server_mode():
    from src.viz import auth_gate
    signed_in = auth_gate.gate()

# Initialize Session State
if 'history_file' not in st.session_state:
    st.session_state['history_file'] = None

# Weekly e-mail: when the app is opened in a new week, last week's report goes out (background thread, once
# per browser session; the database makes sure each week is sent only once)
if not st.session_state.get('weekly_email_checked'):
    st.session_state['weekly_email_checked'] = True
    from src.data.reports.weekly_report import maybe_send_weekly
    maybe_send_weekly()

# Finish a Strava OAuth round trip if we were just redirected back
handle_strava_callback()

# --- 1. RENDER SIDEBAR ---
# The sidebar handles inputs, file uploads, and navigation selection.
app_mode, selected_user, current_file, settings = render_sidebar()

# --- 2. MAIN PAGE LOGIC ---
fresh_file = current_file is not None and theme.new_file(current_file)   # noted on every page, so it counts once
if app_mode == "Dashboard" and fresh_file:
    st.session_state["goto_page"] = "Analyze Upload"         # a file just uploaded or picked: show it, once
    st.rerun()

if app_mode == "Dashboard":
    if selected_user:
        render_overview(selected_user)
    else:
        theme.welcome(has_user=False)

elif app_mode == "Analyze Upload":
    opened = current_file if current_file is not None else st.session_state.get("gallery_file")
    if opened is not None:
        if current_file is None and st.button(t("← All rides"), key="back_to_gallery"):
            st.session_state["gallery_file"] = None
            st.rerun()
        else:
            process_and_display_analysis(opened, selected_user, settings)
    else:
        theme.welcome(has_user=bool(selected_user))
        if selected_user:
            render_gallery(selected_user)

elif app_mode == "Training":
    render_training_page(selected_user)

elif app_mode == "User Corner":
    render_user_corner(selected_user)
    render_history(selected_user)

elif app_mode == "References":
    render_references()
