"""User Corner page: profile summary and ride-history maintenance. The ride history table is render_history."""
import streamlit as st
from src.i18n import t
import pandas as pd
from src.data.processing.history import recompute_history
from src.data.db import set_user_thresholds, set_user_w_prime, DEFAULT_FTP, DEFAULT_LTHR
from src.viz import theme
from src.data.cached import get_user_data, get_user_rides, count_rides_needing_update
from src.viz.formatting import format_duration


def render_history(user_name):
    """Renders the history table purely for viewing stats."""
    st.header(t("📜 Ride History"))
    
    if not user_name:
        st.warning(t("Please select a user in the sidebar to view their history."))
        return

    history = get_user_rides(user_name)
    if not history:
        st.info(t("No rides saved yet."))
        return

    hist_df = pd.DataFrame(history)
    st.info(t("Here is a log of your past rides."))

    hist_df['date_time'] = hist_df['start_local'] if 'start_local' in hist_df.columns else hist_df['date_time']
    cols = ['date_time', 'filename', 'distance_km', 'elevation_m', 'moving_s', 'norm_power',
            'tss', 'tss_source', 'vi', 'ef', 'decoupling_pct']
    view = hist_df[[c for c in cols if c in hist_df.columns]].copy()
    if 'moving_s' in view.columns:
        view['moving_s'] = view['moving_s'].map(lambda x: format_duration(x) if pd.notna(x) else "")
    st.dataframe(
        view.rename(columns={'date_time': t('Date'), 'filename': t('File'), 'distance_km': 'km',
                             'elevation_m': t('Elev (m)'), 'moving_s': t('Moving'), 'norm_power': 'NP',
                             'tss': 'TSS', 'tss_source': t('TSS from'), 'vi': 'VI', 'ef': 'EF',
                             'decoupling_pct': t('Decoupling %')}),
        hide_index=True,
        column_config={"km": st.column_config.NumberColumn(format="%.1f"),
                       "VI": st.column_config.NumberColumn(format="%.2f"),
                       "EF": st.column_config.NumberColumn(format="%.2f"),
                       t("Decoupling %"): st.column_config.NumberColumn(format="%.1f")},
    )


def _render_history_update(user_name, user_data):
    """Offers to rebuild outdated rides from their stored files."""
    n = count_rides_needing_update(user_name)
    if n == 0:
        return
    with st.expander(t('🛠️ Update ride history ({n} rides need updating)', n=n)):
        st.caption(t("These rides were saved by an older version of the app, so they are missing "
                   "newer metrics (moving time, VI, EF, decoupling, zone times, the full power "
                   "curve) or their date. This re-reads the stored files and recomputes them. "
                   "Each ride keeps the FTP it was originally scored with; rides without power "
                   "get an HR-based TSS using your LTHR."))
        if st.button(t("Update ride history")):
            bar = st.progress(0.0, text=t("Recomputing rides..."))
            updated, failed = recompute_history(
                user_name, user_data['ftp'], user_data['lthr'],
                progress=lambda done, total: bar.progress(done / total if total else 1.0,
                                                          text=t("{done}/{total} rides", done=done, total=total)))
            bar.empty()
            if failed:
                st.warning(t("Updated {updated} rides; {failed} could not be read:", updated=updated, failed=len(failed))
                           + "\n\n" + "\n".join(f"- {f}" for f in failed[:10]))
            else:
                st.toast(t('✅ Updated {updated} rides.', updated=updated))
                st.rerun()


def _by_hand(new, old, auto):
    """The value to store as a manual choice; an untouched estimated value keeps following the data."""
    return int(new) if int(new) != int(old) or not auto else None


def _body_controls(user_name, user):
    """Weight and height: they drive W/kg, the aerodynamics and the energy figures, and change over time."""
    from src.data.db import set_user_body
    with st.popover(t("Set weight / height")):
        with st.form(f"body_{user_name}"):
            weight = st.number_input(t("Weight (kg)"), value=float(user['weight']), min_value=20.0, max_value=300.0, step=0.5)
            height = st.number_input(t("Height (cm)"), value=float(user['height']), min_value=100.0, max_value=250.0, step=1.0)
            if st.form_submit_button(t("Save")):
                if set_user_body(user_name, weight, height):
                    st.rerun()
                else:
                    st.error(t("Enter a weight between 20 and 300 kg and a height between 100 and 250 cm."))


def _storage_caption(user_name):
    """On a server with a storage limit: how much of it the rider has used."""
    from src import serverconf
    from src.data.db import stored_bytes
    quota = serverconf.rider_quota_bytes()
    if quota:
        used = stored_bytes(user_name)
        st.caption(t("💾 Storage: {used} of {total} MB used by your ride files.", used=f"{used / 1048576:.1f}",
                     total=f"{quota // 1048576}"))


def _hr_controls(user_name, user):
    """Maximum and resting heart rate: the inputs of TRIMP (heart-rate training load)."""
    from src.data.db import set_user_hr, set_user_sex
    mx, rs = user.get('max_hr'), user.get('rest_hr')
    if mx or rs:
        st.caption(t("❤️ Max HR {max_hr} bpm · resting HR {rest_hr} bpm", max_hr=mx or "–", rest_hr=rs or "–"))
    else:
        st.caption(t("❤️ Set your maximum and resting heart rate to get TRIMP, a training load from heart rate."))
    with st.popover(t("Set max / resting HR")):
        st.markdown(t("**Maximum HR**: the highest you have seen at the end of an all-out effort (not a formula like "
                      "220 − age, which can be 10–20 bpm off). **Resting HR**: lying down, just after waking."))
        with st.form(f"hr_{user_name}"):
            max_hr = st.number_input(t("Maximum HR (bpm)"), value=int(mx) if mx else None, min_value=120, max_value=230,
                                     step=1, placeholder=t("not set"))
            rest_hr = st.number_input(t("Resting HR (bpm)"), value=int(rs) if rs else None, min_value=30, max_value=110,
                                      step=1, placeholder=t("not set"))
            sexes = [None, 'f', 'm']
            sex = st.selectbox(t("Sex"), sexes, index=sexes.index(user.get('sex')) if user.get('sex') in sexes else 0,
                               format_func=lambda s: {None: t("not set"), 'f': t("Female"), 'm': t("Male")}[s],
                               help=t("Only used to pick the Banister TRIMP constants, which were derived separately "
                                      "for men and women. Not set uses the men's constants."))
            if st.form_submit_button(t("Save")):
                if set_user_hr(user_name, max_hr, rest_hr) and set_user_sex(user_name, sex):
                    st.rerun()
                else:
                    st.error(t("The resting heart rate must be lower than the maximum."))
        st.caption(t("New values count for rides saved from now on; run **Update ride history** to apply them to older "
                     "rides."))


def _timezone_control(user_name, user):
    """The rider's time zone: which day a ride belongs to (a 23:30 ride is that evening, not tomorrow in UTC)."""
    from zoneinfo import available_timezones
    from src.analysis.dates import resolve_timezone
    from src.data.db import set_user_timezone
    zones = sorted(available_timezones()) or ["UTC"]
    current = resolve_timezone(user.get('timezone'))
    if current not in zones:
        zones.append(current)
    with st.expander(t("🕒 Time zone: {zone}", zone=current)):
        st.caption(t("Rides are stored in UTC. Your time zone decides which day each ride counts for in the training "
                   "load, the weekly report and the period filters. Until you choose, this computer's zone is used."))
        choice = st.selectbox(t("Time zone"), zones, index=zones.index(current), key="tz_select")
        if choice != current and st.button(t("Save time zone"), key="tz_save"):
            set_user_timezone(user_name, choice)
            st.rerun()


def _threshold_controls(user_name, user):
    """Says where FTP / LTHR come from and lets the rider set them by hand or hand them back to the data."""
    notes = [t("{label} is estimated from your rides (95 % of the best 20 minutes; {default} until a ride has one)",
               label=label, default=default)
             for label, default, auto in (("FTP", f"{DEFAULT_FTP} W", user.get('ftp_auto')),
                                          ("LTHR", f"{DEFAULT_LTHR} bpm", user.get('lthr_auto'))) if auto]
    if notes:
        st.caption("ℹ️ " + "; ".join(notes) + ".")
    with st.popover(t("Set FTP / LTHR / W′")):
        st.markdown(theme.ftp_help())
        st.markdown(theme.lthr_help())
        st.markdown(theme.w_prime_help())
        with st.form(f"thresholds_{user_name}"):
            ftp = st.number_input(t("FTP (Watts)"), value=int(user['ftp']), min_value=1, step=5)
            lthr = st.number_input(t("LTHR (bpm)"), value=int(user['lthr']), min_value=1, step=1)
            wprime = st.number_input("W′ (kJ)", value=round((user.get('w_prime') or 20000) / 1000, 1),
                                     min_value=1.0, step=0.5)
            if st.form_submit_button(t("Save by hand")):
                set_user_w_prime(user_name, wprime * 1000)
                set_user_thresholds(user_name, ftp=_by_hand(ftp, user['ftp'], user.get('ftp_auto')),
                                    lthr=_by_hand(lthr, user['lthr'], user.get('lthr_auto')))
                st.rerun()
        a1, a2 = st.columns(2)
        if a1.button(t("Estimate FTP from rides"), key=f"auto_ftp_{user_name}", disabled=bool(user.get('ftp_auto'))):
            set_user_thresholds(user_name, auto_ftp=True)
            st.rerun()
        if a2.button(t("Estimate LTHR from rides"), key=f"auto_lthr_{user_name}", disabled=bool(user.get('lthr_auto'))):
            set_user_thresholds(user_name, auto_lthr=True)
            st.rerun()


def render_user_corner(user_name):
    st.header(t("👤 User Corner"))

    if not user_name:
        st.warning(t("Please select a user in the sidebar to view profile details."))
        return
        
    user_data = get_user_data(user_name)
    if not user_data:
        st.error(t("User data not found."))
        return

    # 1. Profile Summary
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("FTP", f"{user_data['ftp']} W")
    c2.metric("LTHR", f"{user_data['lthr']} bpm")
    c3.metric("W′", f"{(user_data.get('w_prime') or 20000) / 1000:.1f} kJ", help=theme.w_prime_help())
    c4.metric(t("Weight"), f"{user_data['weight']} kg")
    _threshold_controls(user_name, user_data)
    _storage_caption(user_name)
    _body_controls(user_name, user_data)
    _hr_controls(user_name, user_data)
    _timezone_control(user_name, user_data)
    
    st.markdown("---")

    from src.viz.bikes import render_bikes
    render_bikes(user_name)
    st.markdown("---")

    _render_history_update(user_name, user_data)

    from src.viz.connections import render_connections
    render_connections()
    st.markdown("---")

    from src.viz.weekly_email import render_weekly_email
    render_weekly_email(user_name)
    st.markdown("---")

    from src.viz.phone_app import render_phone_app
    render_phone_app(user_name)
    st.markdown("---")

    st.info(t("Charts and analytics are on the **Training** page, including your critical-power model and the "
            "buttons that save it to your profile."))
