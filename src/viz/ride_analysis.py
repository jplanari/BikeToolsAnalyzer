"""Analyze Upload page: parse a ride, compute its metrics and draw the analysis."""
import streamlit as st
import pandas as pd
import numpy as np
import hashlib
from streamlit_folium import st_folium
import plotly.graph_objects as go
from src.data.parsers.gpx import calculate_bearing
from src.viz.figstyle import tidy
from src.data.parsers.fit import get_fit_laps, get_fit_lap_spans
from src.data.processing.pipeline import prepare_ride, summarize_ride, ride_kind, metrics_for_storage
from src.viz.plots import (plot_elevation,
                           plot_x_time,
                           plot_power_curve,
                           plot_zone_distribution,
                           plot_power_budget,
                           plot_w_prime_balance)
from src.analysis.power import (power_curve, time_in_zones, coggan_zones, calculate_w_prime_balance, w_prime_needed,
                                w_prime_balance_differential)
from src.analysis.hr import estimate_hr_threshold, time_in_hr_zones
from src.analysis import power_profile as pp
from src.data.db import (save_ride, is_duplicate_message, build_ride_metadata, get_ride_start_times, set_user_w_prime, get_ride_bike,
                         get_ride_weather, save_ride_weather)
from src.data.imports.strava_import import _is_near, DUPLICATE_START_TOLERANCE_S
from src.data.cached import get_user_best_power, get_power_records, get_user_data
from src.analysis.climbs import detect_climbs
from src.viz.maps import create_route_map
from src.physics.aerodyn import (calculate_CdA, cda_with_confidence, calculate_power_components, BIKE_MASS_KG, CRR,
                                 CDA_ESTIMATE_NOTE, RELIABILITY_NOTE)
from src.data.providers.weather import load_or_fetch, weather_summary
from src.physics.thermal import calculate_thermal_profile, CLOTHING_CATALOG
from src.viz.formatting import format_duration, show_centered
from src.viz.segment_analysis import render_segment_analysis
from src.viz.sections import section_picker, remembered
from src.viz.bikes import choose_ride_bike
from src.analysis.bikes import bike_physics, label as bike_label
from src.viz import timeseries as ts
from src.analysis import balance as bal
from src.viz.fuel import render_fuel_summary
from src.viz.save_file import file_button
from src.i18n import t, mark, tr
from src.i18n import session as i18n_session


@st.cache_data(show_spinner=False)
def run_heavy_analysis(df, bike_mass, crr, drivetrain_loss, rider_mass, ftp, w_prime_cap_j=20000):
    """
    Bundles all heavy math into one cached function.
    Returns: (df_enriched, climbs_list, power_components_df)
    """
    # 1. Physics Engine (Aerodyn)
    # Note: calculate_power_components returns a separate DF, 
    # but we might want to attach CdA to the main DF too.
    p_comps = calculate_power_components(
        df, 
        rider_mass=rider_mass, 
        bike_mass=bike_mass, 
        crr=crr, 
        drivetrain_loss=drivetrain_loss
    )
    
    # 2. Climb Detection
    climbs = detect_climbs(df)
    
    # 3. W' Balance (if FTP exists). A ride that uses more than the rider's W' means the stored figure is too low:
    # the balance is recalculated with the W' the ride needed, and the Power section offers to save it.
    if ftp and 'power' in df.columns:
        needed = w_prime_needed(df['power'], ftp)
        used = w_prime_cap_j
        if needed > w_prime_cap_j:
            used = float(np.ceil(needed / 100.0) * 100.0)         # round up to 0.1 kJ
        df['w_prime_balance'] = calculate_w_prime_balance(df['power'], ftp, w_prime_cap_j=used)
        df.attrs['w_prime'] = {'profile': float(w_prime_cap_j), 'needed': needed, 'used': used}
    else:
        df['w_prime_balance'] = np.nan
        df.attrs.pop('w_prime', None)

    return df, climbs, p_comps

GOOD_PCT = 5.0                    # Friel: under this the aerobic base holds up
RELIABLE_DECOUPLING_S = 3600      # his guide: an hour or more of steady riding


def process_and_display_analysis(file_obj, user_name, settings):
    """Main logic to parse GPX, calculate stats, and render plots."""
    
    file_bytes = file_obj.getvalue()
    filename = file_obj.name.lower()

    bike, bike_id = choose_ride_bike(user_name, file_bytes)
    bike_mass, crr = bike_physics(bike)
    settings['bike_mass'], settings['crr'], settings['bike_name'] = bike_mass, crr, bike_label(bike)

    saved = get_ride_bike(user_name, file_bytes) if user_name else None
    stored_weather = get_ride_weather(user_name, saved[0]) if saved else None

    with st.spinner(t('Processing {name} and fetching weather...', name=file_obj.name)):
        try:
            df, total_dist, total_ascent = prepare_ride(filename, file_bytes)
            laps_df = get_fit_laps(file_bytes) if ride_kind(filename, file_bytes) == "fit" else None
            lap_spans = get_fit_lap_spans(file_bytes) if ride_kind(filename, file_bytes) == "fit" else None

            # Physics prep + weather: the stored one if the ride was saved, else the service (df unchanged on failure)
            df['bearing'] = calculate_bearing(df)
            df, weather, weather_message = load_or_fetch(df, stored_weather)
        except Exception as e:
            st.error(t('Error parsing ride file: {e}', e=e))
            return

        current_ftp = settings['ftp']
        summary = summarize_ride(df, current_ftp, settings.get('lthr'), get_user_data(user_name) if user_name else None)
        duration_s = summary['duration_s']
        avg_speed = summary['avg_speed_kph']
        avg_power = summary['avg_power']
        norm_power = summary['norm_power']

        with st.spinner(t("Running analysis engine...")):
            df, climbs, p_comps = run_heavy_analysis(
                df,
                bike_mass=bike_mass,
                crr=crr,
                drivetrain_loss=0.03,
                rider_mass=settings['weight'],
                ftp=current_ftp,
                w_prime_cap_j=settings.get('w_prime') or 20000.0
            )

        ride_if = summary['if']
        ride_tss = summary['tss']
        ride_kj = summary['kj']
        current_curve = summary['power_curve']
        settings['w_prime_cap'] = (df.attrs.get('w_prime') or {}).get('used') or (settings.get('w_prime') or 20000.0)

        # Auto-Save
        if user_name:
             _save_ride_to_db(user_name, file_obj.name, file_bytes, df, total_dist, total_ascent, summary, bike_id)
             _keep_weather(user_name, file_bytes, weather, stored_weather)

    if weather_message:
        st.caption(t('🌫️ {weather_message} The aerodynamics use no wind.', weather_message=weather_message))

    # Detect Climbs
    detected_climbs = climbs

    stored = get_ride_bike(user_name, file_bytes) if user_name else None       # saved above: its id logs the fuelling
    _render_sections(df, summary, settings, file_obj.name, total_dist, total_ascent, detected_climbs, laps_df,
                     lap_spans, p_comps, user_name, db_ride_id=stored[0] if stored else None)


# Only the chosen section is drawn (and its charts built); a fragment, so switching section does not re-run the
# analysis above. Older Streamlit: a plain function.
_fragment_decorator = getattr(st, "fragment", lambda func: func)


def _fragment(func):
    return _fragment_decorator(i18n_session.keeps_language(func))


@_fragment
def _render_sections(df, summary, settings, filename, total_dist, total_ascent, climbs, laps_df, lap_spans, p_comps,
                     user_name, db_ride_id=None):
    ride_id = _thermal_ride_id(df)
    has_power = 'power' in df.columns and df['power'].notna().any()
    sections = [mark("📊 Summary"), mark("📈 Time series"), mark("⚡ Power")]
    if has_power and 'speed' in df.columns:
        sections.append(mark("💨 Aero"))
    if has_power:
        sections.append(mark("🔥 Thermal"))
    sections.append(mark("📐 Segments"))
    section = section_picker(sections, key=f"ride_section_{ride_id}")

    if section == "📊 Summary":
        _render_summary(df, summary, filename, total_dist, total_ascent, laps_df, climbs, weight=settings.get('weight'),
                        db_ride_id=db_ride_id, user_name=user_name)
        _render_report_expander(df, summary, settings, filename, total_dist, total_ascent, climbs, laps_df, user_name)
    elif section == "📈 Time series":
        _render_time_series(df)
    elif section == "⚡ Power":
        _render_power(df, settings, summary['power_curve'], user_name, summary.get('decoupling_pct'))
    elif section == "💨 Aero":
        _render_aero(df, settings, p_comps)
    elif section == "🔥 Thermal":
        _render_thermal_analysis(df, settings['weight'], settings['height'], settings.get('ftp'))
    else:
        _ensure_cda(df, settings)                       # the climb estimator starts from the ride's CdA
        render_segment_analysis(df, settings, lap_spans, climbs, ride_id=ride_id)


def _render_summary(df, summary, filename, total_dist, total_ascent, laps_df, climbs, weight=None, db_ride_id=None,
                    user_name=None):
    duration_s = summary['duration_s']
    avg_speed = summary['avg_speed_kph']
    avg_power = summary['avg_power']
    norm_power = summary['norm_power']
    ride_if = summary['if']
    ride_tss = summary['tss']
    ride_kj = summary['kj']

    st.subheader(t("Ride Summary"))
    
    # Display Weather Badge if data exists
    wx = weather_summary(df)
    if wx:
        st.caption(t('🌤️ Weather ({source}): {wx}', source=df.attrs.get('weather_source', 'service'), wx=wx))
    
    dHHMMSS = format_duration(duration_s)
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric(t("Distance"), f"{total_dist/1000:.2f} km")
    c2.metric(t("Elevation"), f"{int(total_ascent)} m")
    c3.metric(t("Avg Speed"), f"{avg_speed:.1f} km/h")
    c4.metric(t("Avg Power"), f"{int(avg_power)} W" if avg_power else t("N/A"))
    c5.metric(t("Duration"), f"{dHHMMSS}")
    
    st.subheader(t("Performance Metrics"))
    c6, c7, c8, c9 = st.columns(4)
    c6.metric(t("Norm Power"), f"{int(norm_power)} W" if norm_power else t("N/A"))
    c7.metric(t("Intensity Factor"), f"{ride_if:.2f}" if norm_power else t("N/A"))
    if summary['tss_source'] == 'hr':
        c8.metric("TSS (HR)", f"{round(ride_tss)}",
                  help=t("No power data: estimated from heart rate vs your LTHR (hrTSS). "
                       "Less precise than power-based TSS."))
    else:
        c8.metric("TSS", f"{round(ride_tss)}" if summary['tss_source'] else t("N/A"))
    c9.metric(t("Work"), f"{int(ride_kj)} kJ" if norm_power else t("N/A"))

    q1, q2, q3, q4 = st.columns(4)
    q1.metric(t("Moving Time"), format_duration(summary['moving_time_s']))
    q2.metric(t("Variability Index"), f"{summary['vi']:.2f}" if summary['vi'] else t("N/A"),
              help=t("NP / average power. ~1.00-1.05 = steady (TT, endurance); >1.15 = very variable (crits, group rides)."))
    q3.metric(t("Efficiency Factor"), f"{summary['ef']:.2f}" if summary['ef'] else t("N/A"),
              help=t("NP / average heart rate. Compare across similar endurance rides: rising EF = improving aerobic fitness."))
    dec = summary['decoupling_pct']
    q4.metric(t("Aerobic Decoupling"), f"{dec:.1f} %" if dec is not None else t("N/A"),
              help=t("Drift of power:HR between the first and second half (Pa:HR). Under ~5 % on a long steady ride "
                   "suggests good aerobic endurance. Needs 20+ min with power and HR; not meaningful for intervals."))
    
    _render_trimp(summary)

    if summary.get('carb_g') is not None:
        render_fuel_summary(summary, weight, ride_id=db_ride_id, user_name=user_name)

    if summary.get('bal_right_pct') is not None:
        _render_balance_summary(summary)

    fixed = summary.get('cleaned') or {}
    if sum(fixed.values()):
        parts = [f"{n} {name}" for name, n in ((t("power"), fixed.get('power', 0)),
                 (t("heart-rate"), fixed.get('hr', 0)), (t("cadence"), fixed.get('cadence', 0))) if n]
        st.caption(t("🧹 Removed impossible sensor readings before scoring: {parts} samples.", parts=", ".join(parts)))

    st.markdown("---")
    _render_route(df, climbs)

    if laps_df is not None:
        # Extract laps and show summary
        st.subheader(t("Laps Summary"))
        if not laps_df.empty:
            with st.expander(t("⏱️ Laps / Intervals")):
                st.dataframe(laps_df.rename(columns=tr))


def _render_trimp(summary):
    """Heart-rate training load (TRIMP), Edwards and Banister. Needs max (and resting) HR in the profile."""
    if not summary.get('avg_hr'):
        return
    ed, ban = summary.get('trimp_edwards'), summary.get('trimp_banister')
    if ed is None and ban is None:
        st.caption(t("ℹ️ Set your maximum and resting heart rate in the User Corner to see TRIMP for this ride."))
        return
    r1, r2, _, _ = st.columns(4)
    r1.metric(t("TRIMP (Edwards)"), f"{ed:.0f}" if ed is not None else t("N/A"),
              help=t("Minutes in five heart-rate zones of 10 % of your maximum, weighted 1 to 5 (Edwards 1993)."))
    sex = summary.get('trimp_sex')
    which = (t("Uses the constants derived for women.") if sex == 'f' else
             t("Uses the constants derived for men.") if sex == 'm' else
             t("No sex in your profile, so the men's constants are used; for women that reads about 5–20 % low. "
               "Set it in the User Corner."))
    r2.metric(t("TRIMP (Banister)"), f"{ban:.0f}" if ban is not None else t("N/A"),
              help=t("Minutes weighted by heart-rate reserve, rising exponentially with intensity (Banister 1991). "
                     "Needs resting HR.") + " " + which)


def _render_balance_summary(summary):
    """Left/right balance of the ride (dual-sided power meters only)."""
    st.subheader(t("Pedal balance"))
    right = summary['bal_right_pct']
    b1, b2, b3, b4 = st.columns(4)
    b1.metric(t("Left / right split"), bal.split_text(right, 1),
              help=t("Share of the work done by each leg, left first, weighted by power. Even is about 50 / 50; "
                     "within 48–52 % is typical."))
    first, last = summary.get('bal_first_pct'), summary.get('bal_last_pct')
    b2.metric(t("Drift, start to end"), f"{last - first:+.1f} pts" if first is not None and last is not None else t("N/A"),
              help=t("Change of the right leg's share between the first and the last third of the pedalling time. "
                     "Needs 20+ minutes of pedalling; a growing drift on long rides points to one side tiring first."))
    te = (summary.get('te_l'), summary.get('te_r'))
    ps = (summary.get('ps_l'), summary.get('ps_r'))
    pair = lambda v: f"{v[0]:.0f} / {v[1]:.0f} %" if v[0] is not None and v[1] is not None else t("N/A")
    b3.metric(t("Torque effectiveness"), pair(te),
              help=t("Left / right. The share of each pedal stroke that pushes the crank forward."))
    b4.metric(t("Pedal smoothness"), pair(ps),
              help=t("Left / right. How evenly the power is spread over the pedal stroke."))
    word = bal.verdict(right)
    if word:
        st.caption(t("{word}. The channel \"Right leg (%)\" in Time series shows how it moved during the ride.",
                     word=tr(bal.VERDICTS[word])))


def _thermal_ride_id(df):
    """Key of the stored thermal simulation: which ride it belongs to."""
    return f"{len(df)}_{str(df['time'].iloc[0]) if 'time' in df.columns else '0'}"


def _render_report_expander(df, summary, settings, filename, total_dist, total_ascent, climbs, laps_df, user_name):
    """PDF of this ride. Built on click (matplotlib is slow-ish) and kept for the download button; it includes
    the thermal simulation when it has been run for this very ride."""
    ride_id = hashlib.md5(f"{filename}{len(df)}".encode()).hexdigest()
    with st.expander(t("📄 PDF report of this ride")):
        if st.button(t("Create report"), key="ride_report_make"):
            from src.data.reports.ride_report_data import collect_ride_report
            from src.viz.ride_report_pdf import build_ride_report_pdf
            with st.spinner(t("Building the report…")):
                best_curve = recent_curve = None
                if user_name and 'power' in df.columns:
                    best_curve = get_user_best_power(user_name)
                    today = pd.Timestamp.today().normalize()
                    recent_curve = pp.as_dict(pp.best_curve(
                        get_power_records(user_name, today - pd.Timedelta(days=89), today)))
                stored = st.session_state.get('thermal_results')
                thermal = stored['df'] if stored and stored.get('id') == _thermal_ride_id(df) else None
                data = collect_ride_report(df, summary, settings, filename.rsplit('.', 1)[0], total_dist, total_ascent,
                                           climbs=climbs, best_curve=best_curve, recent_curve=recent_curve,
                                           laps=laps_df, thermal=thermal, user_name=user_name)
                st.session_state['ride_report_pdf'] = (ride_id, build_ride_report_pdf(data), thermal is not None)
        ready = st.session_state.get('ride_report_pdf')
        if ready and ready[0] == ride_id:
            file_button(ready[1], f"ride-report-{filename.rsplit('.', 1)[0]}.pdf", key="ride_report_dl")
            if not ready[2]:
                st.caption(t("The thermal chart is left out: run the thermal simulation above first, then create the report again."))


def _already_in_history(user_name, stats):
    """True when a saved ride starts within a couple of minutes of this one: the same ride from another source
    (Strava vs Wahoo vs an upload) must not be counted twice in the training load."""
    start = pd.to_datetime(stats.get('date'), errors='coerce', utc=True)
    if pd.isna(start):
        return False
    return _is_near(start.tz_convert(None), get_ride_start_times(user_name), DUPLICATE_START_TOLERANCE_S)


def _keep_weather(user_name, file_bytes, payload, stored):
    """Saves the ride's weather with the ride (once saved), so reopening it and the weekly report need no network."""
    if payload is None or payload == stored:
        return
    found = get_ride_bike(user_name, file_bytes)
    if found:
        save_ride_weather(user_name, found[0], payload)


def _save_ride_to_db(user_name, filename, file_bytes, df, dist, ele, summary, bike_id=None):
    """Helper to handle database saving logic."""
    stats = build_ride_metadata(df, dist, ele, summary['avg_speed_kph'], summary['norm_power'],
                                summary['tss'], summary['if'], filename=filename,
                                metrics=metrics_for_storage(summary))
    stats['bike_id'] = bike_id
    power_curve_dict = summary['power_curve']

    if 'saved_hashes' not in st.session_state:
        st.session_state['saved_hashes'] = set()
        
    file_hash = hashlib.md5(file_bytes).hexdigest()
    
    if file_hash not in st.session_state['saved_hashes'] and _already_in_history(user_name, stats):
        st.session_state['saved_hashes'].add(file_hash)
        st.toast(t("Already in your history (same start time): not saved twice."))
    elif file_hash not in st.session_state['saved_hashes']:
        success, msg = save_ride(user_name, filename, file_bytes, stats, power_curve_dict)
        if success:
            st.toast(t('✅ Saved to History: {filename}', filename=filename))
            st.session_state['saved_hashes'].add(file_hash)
        elif is_duplicate_message(msg):
            st.session_state['saved_hashes'].add(file_hash)
        else:
            st.error(t('Save Error: {msg}', msg=msg))


def _ensure_cda(df, settings):
    """CdA per sample, its aerodynamic power and the ride's overall CdA (always a value, with its level: measured,
    rough or assumed), attached to df. Used by the Aero section and as the starting point of the climb estimator."""
    physics = dict(rider_mass=settings.get('weight', 70), bike_mass=settings.get('bike_mass') or BIKE_MASS_KG,
                   crr=settings.get('crr') or CRR)
    if 'power' in df.columns and 'speed' in df.columns:
        df['cda'], df['p_aero'] = calculate_CdA(df, **physics)
    fit = cda_with_confidence(df, **physics)
    df.attrs['cda_est'] = fit['cda']
    return fit


def _render_route(df, detected_climbs):
    st.subheader(t("Route"))
    map_obj = create_route_map(df, detected_climbs)
    if map_obj is None:
        st.warning(t("No GPS coordinates found."))
        show_centered(plot_elevation(df))
        return
    left, right = st.columns([3, 2])
    with left:
        try:
            st_folium(map_obj, height=420, use_container_width=True, returned_objects=[], key="route_map")
        except TypeError:                                    # older streamlit-folium
            st_folium(map_obj, width=700, height=420, returned_objects=[], key="route_map")
    right.plotly_chart(plot_elevation(df), use_container_width=True)


def _render_time_series(df):
    st.subheader(t("Time series"))
    channels = ts.available(df)
    if not channels:
        st.info(t("This ride has no power, heart rate, speed or cadence data."))
        return
    default = [c for c in ("Power",) if c in channels] or channels[:1]
    chosen = remembered(st.multiselect, "ts_channels", default, t("Channels under the elevation profile"),
                        options=channels, max_selections=6, format_func=tr)
    st.caption(t('Smoothed with a {smoothing_s} s moving average. Drag or scroll to zoom along the route (the '
                    'vertical scales stay whole), double-click to reset.', smoothing_s=ts.SMOOTHING_S))
    st.plotly_chart(ts.build_figure(df, [x for x in chosen if x in channels]),
                    use_container_width=True, key="ts_chart", config=ts.PLOT_CONFIG)


def cda_label(fit, bridged=""):
    """Title and help text of the CdA figure, according to how it was obtained."""
    if fit['level'] == 'measured':
        return (t("CdA (estimate)"),
                t("Least-squares fit over {minutes} min faster than 18 km/h. ", minutes=fit['seconds'] // 60)
                + tr(CDA_ESTIMATE_NOTE) + t(" It absorbs any error in weight, rolling resistance, wind and gradient.")
                + bridged)
    if fit['level'] == 'rough':
        return (t("CdA (rough)"),
                t("Fit over {minutes} min of riding at any speed above 11 km/h. ", minutes=fit['seconds'] // 60)
                + tr(RELIABILITY_NOTE['rough']) + bridged)
    return t("CdA (assumed)"), tr(RELIABILITY_NOTE['assumed'])


def _render_aero(df, settings, p_comps):
    st.subheader(t("💨 Aerodynamic Analysis & Power Budget"))
    fit = _ensure_cda(df, settings)
    if settings.get('bike_name'):
        st.caption(t('Power balance with {bike_name} and {weight:.0f} kg rider. CdA is an estimate computed from '
                        'the ride.', bike_name=settings['bike_name'], weight=settings['weight']))
    avg_p_aero = df['p_aero'].mean() if 'p_aero' in df.columns else None
    c1, c2 = st.columns(2)
    tunnel = fit.get('tunnel_seconds') or 0
    bridged = (t(" Includes {minutes} min {seconds} s where the speed was lost while pedalling (a tunnel), "
                 "taken at the stretch's average speed.", minutes=tunnel // 60, seconds=tunnel % 60) if tunnel else "")
    label, help_text = cda_label(fit, bridged)
    c1.metric(label, f"{fit['cda']:.3f} m²", help=help_text)
    c2.metric(t("Avg Aero Power"), f"{int(avg_p_aero)} W" if pd.notna(avg_p_aero) else t("N/A"))
    no_wind = "wind_speed" not in df.columns
    if fit['level'] == 'measured':
        st.caption("⚠️ " + tr(CDA_ESTIMATE_NOTE)
                   + (t(" No wind data for this ride: still air is assumed, which understates the CdA "
                        "when there was a head wind.") if no_wind else ""))
    else:
        st.warning(tr(RELIABILITY_NOTE[fit['level']]))

    st.markdown(t("**Power Budget: Where did your watts go?**"))
    with st.spinner(t("Calculating power components...")):
        df['p_grav'], df['p_roll'], df['p_accel'] = p_comps
        if not df.empty:
            show_centered(plot_power_budget(df))

    st.subheader(t("CdA estimate"))
    if 'cda' in df.columns:
        show_centered(plot_x_time(df, 'cda', t('CdA estimate (m²)')))
    else:
        st.info(t("No CdA data available."))


def _render_w_prime_notice(df, settings, user_name):
    """When the ride used more W' than the profile has: say so, show the recalculated balance, offer to save it."""
    info = df.attrs.get('w_prime')
    if not info or info['used'] <= info['profile']:
        return
    st.warning(t('This ride used **{needed:.1f} kJ** above your threshold power, more than the **{profile:.1f} '
                    'kJ** W′ in your profile, so your real W′ is at least that. The chart below is recalculated '
                    'with W′ = **{used:.1f} kJ**.', needed=info['needed'] / 1000, profile=info['profile'] / 1000, used=info['used'] / 1000))
    st.caption(t("If it was a long, steady hard ride, your threshold power (FTP / CP) may be higher rather than your W′."))
    if user_name and st.button(t('Set my W′ to {used:.1f} kJ', used=info['used'] / 1000), key=f"set_wprime_{user_name}",
                               help=t("Saves it in your profile; the next rides start from it.")):
        set_user_w_prime(user_name, info['used'])
        st.rerun()


def _render_decoupling(df, pct):
    """Aerobic decoupling (the ride's stored Pa:HR figure, ride_metrics.aerobic_decoupling): how much the power per
    heart beat falls from the first to the second half of the pedalling time."""
    if pct is None or 'power' not in df.columns or 'hr' not in df.columns:
        return
    pedalling = int(((df['power'] > 0) & (df['hr'] > 0)).sum())
    d = {'pct': float(pct), 'minutes': pedalling / 60.0, 'reliable': pedalling >= RELIABLE_DECOUPLING_S}
    st.subheader(t("Aerobic decoupling"))
    verdict = (t("Your aerobic base held up: the second half was about as efficient as the first.")
               if d['pct'] < GOOD_PCT else
               t("Efficiency dropped in the second half: fatigue, heat or fuelling is catching up with you."))
    st.metric(t("Power per heartbeat, first half vs second"), f"{d['pct']:+.1f} %",
              help=t("Friel's decoupling over {minutes} min of riding. Under 5 % is a good aerobic base; a bigger drop "
                     "is a sign of drift. A negative figure (second half more efficient) is common after a warm-up.",
                     minutes=int(d['minutes'])))
    st.caption(verdict + ("" if d['reliable'] else
                          t(" The ride is under an hour, so this is only a rough indication.")))


def _render_power(df, settings, current_curve, user_name, decoupling_pct=None):
    st.subheader(t("W' Balance"))
    _render_w_prime_notice(df, settings, user_name)
    if 'w_prime_balance' in df.columns:
        model = remembered(st.radio, "w_prime_model", "integral", t("W′ model"), ["integral", "differential"],
                           horizontal=True, format_func=lambda m: {"integral": t("Integral (Skiba 2012)"),
                                                                   "differential": t("Differential (Skiba 2015)")}[m],
                           help=t("Integral: W′ recovers with a fixed 546 s time constant. Differential: recovery is "
                                  "faster the easier you ride and the emptier the tank; it predicted exhaustion more "
                                  "closely in a validation study."))
        shown = df
        if model == "differential" and 'power' in df.columns and settings.get('ftp'):
            cap = (df.attrs.get('w_prime') or {}).get('used') or settings['w_prime_cap']
            shown = df.assign(w_prime_balance=w_prime_balance_differential(df['power'], settings['ftp'], cap))
        show_centered(plot_w_prime_balance(shown, settings['w_prime_cap']))
    else:
        st.info(t("No W' Balance data available."))

    if 'power' in df.columns:
        st.subheader(t("Power Curve"))
        best_curve, recent_curve = None, None
        if user_name:
            best_curve = get_user_best_power(user_name)
            today = pd.Timestamp.today().normalize()
            recent_curve = pp.as_dict(pp.best_curve(
                get_power_records(user_name, today - pd.Timedelta(days=89), today)))

        show_centered(plot_power_curve(power_curve(df['power']), best_curve, recent_curve))
        _render_decoupling(df, decoupling_pct)

    st.subheader(t("Zone Distribution"))
    c1, c2 = st.columns(2)
    if 'power' in df.columns and settings['ftp']:
        zones = coggan_zones(settings['ftp'])
        times = time_in_zones(df['power'], zones)
        fig = plot_zone_distribution(times, t("Power Zones"))
        if fig: c1.plotly_chart(fig, use_container_width=True)

    active_lthr = settings['lthr']
    if not active_lthr and 'hr' in df.columns:
        est, _ = estimate_hr_threshold(df['hr'])
        active_lthr = est

    if 'hr' in df.columns and active_lthr:
        times = time_in_hr_zones(df['hr'], active_lthr)
        fig = plot_zone_distribution(times, t("Heart Rate Zones"))
        if fig: c2.plotly_chart(fig, use_container_width=True)


TEMP_SOURCES = {'device': mark("Head unit sensor"), 'weather': mark("Weather service (air)"),
                'default': mark("None: 15 °C assumed")}


def _has(df, col):
    return col in df.columns and pd.to_numeric(df[col], errors='coerce').notna().any()


def _thermal_air_temperature(df):
    """
    The ride with the air temperature the heat model will use in temp_c, and which source it is. The head unit's
    sensor reads warm in sun, from its own electronics and while it settles after being indoors; the weather
    service gives the hourly air temperature at the ride's position. With both, the rider chooses.
    """
    weather = _has(df, 'weather_temp_c')
    device = _has(df, 'temp_c') and not (                  # without a sensor, temp_c is the weather service's copy
        weather and np.allclose(pd.to_numeric(df['temp_c'], errors='coerce'),
                                pd.to_numeric(df['weather_temp_c'], errors='coerce'), equal_nan=True))
    options = [k for k, ok in (('device', device), ('weather', weather)) if ok]
    if not options:
        source = 'default'
    elif len(options) == 1:
        source = options[0]
    else:
        source = remembered(st.radio, "thermal_temp_source", 'device', t("Air temperature from"), options,
                            horizontal=True, format_func=lambda k: tr(TEMP_SOURCES[k]),
                            help=t("The head unit's sensor is inside the device: in sun, on slow climbs and for the "
                                   "first minutes after being indoors it reads warmer than the air. The weather "
                                   "service gives the hourly air temperature in the shade at the ride's position."))
    parts = []
    if device:
        d = pd.to_numeric(df['temp_c'], errors='coerce')
        parts.append(t("head unit {lo:.0f}–{hi:.0f} °C (start {start:.0f} °C)", lo=d.min(), hi=d.max(),
                       start=d.dropna().iloc[0]))
    if weather:
        w = pd.to_numeric(df['weather_temp_c'], errors='coerce')
        parts.append(t("weather service {lo:.0f}–{hi:.0f} °C", lo=w.min(), hi=w.max()))
    st.caption(t("Air temperature used: **{source}**", source=tr(TEMP_SOURCES[source]))
               + (" · " + "; ".join(parts) if parts else ""))
    out = df
    if source == 'weather':
        out = df.assign(temp_c=df['weather_temp_c'])
    elif source == 'default' and 'temp_c' in df.columns:
        out = df.drop(columns='temp_c')
    return out, source


def _render_thermal_analysis(df, user_weight, user_height, ftp=None):
    """
    Renders the Thermal Analysis interface with Distance x Elevation plot.
    """
    st.subheader(t("🔥 Thermal Analysis"))
    
    # Unique ID for session state
    current_ride_id = _thermal_ride_id(df)

    with st.expander(t("⚙️ Configure Thermal Model"), expanded=False):
        # Clothing Selector
        default_kit = [mark("Summer Jersey"), mark("None (Shorts only)")]
        selected_clothing = remembered(
            st.multiselect, "thermal_clothing_multiselect", [k for k in default_kit if k in CLOTHING_CATALOG],
            t("Select Clothing Layers Worn:"), options=list(CLOTHING_CATALOG.keys()), format_func=tr)
        
        total_clo = sum([CLOTHING_CATALOG[item] for item in selected_clothing])
        st.caption(t('Total Insulation: **{total_clo:.2f} Clo**', total_clo=total_clo))
        model_df, source = _thermal_air_temperature(df)
        
        # Trigger Button
        if st.button(t("Run Thermal Simulation")):
            with st.spinner(t("Simulating thermodynamics...")):
                thermal_df = calculate_thermal_profile(
                    model_df, 
                    rider_weight_kg=user_weight, 
                    rider_height_cm=user_height, 
                    clothing_items=selected_clothing,
                    ftp=ftp
                )
                
                # Save to session state
                st.session_state['thermal_results'] = {
                    'id': current_ride_id,
                    'df': thermal_df,
                    'source': source,
                }

    # Plotting Logic
    if 'thermal_results' in st.session_state:
        stored_result = st.session_state['thermal_results']
        
        if stored_result['id'] == current_ride_id:
            thermal_df = stored_result['df']
            used = stored_result.get('source')
            if used:
                st.caption(t("Simulated with air temperature from: {source}", source=tr(TEMP_SOURCES[used])))
                if used != source:
                    st.info(t("The air temperature source was changed: press **Run Thermal Simulation** again "
                              "to see its effect."))
            
            # --- PREPARE DATA ---
            # X-Axis: Distance in km
            if 'dist_m' in df.columns:
                x_data = df['dist_m'] / 1000.0
                x_label = t("Distance (km)")
            else:
                x_data = thermal_df.index
                x_label = t("Index")

            # Y-Axis 2: Elevation (Handle naming variations)
            if 'ele' in thermal_df.columns:
                ele_data = thermal_df['ele']
            elif 'elevation' in thermal_df.columns:
                ele_data = thermal_df['elevation']
            elif 'altitude' in thermal_df.columns:
                ele_data = thermal_df['altitude']
            else:
                ele_data = [0] * len(thermal_df)

            # --- PLOT ---
            fig = go.Figure()
            
            # 1. Elevation Profile (Background Area) 

            fig.add_trace(go.Scatter(
                x=x_data,
                y=ele_data,
                name=t("Elevation (m)"),
                line=dict(width=1, color='gray'),
                fill='tozeroy',
                fillcolor='rgba(128, 128, 128, 0.2)', # Transparent gray
                yaxis='y2',
                hoverinfo='y'
            ))

            # 2. Optimal & Heat Stress Zones (Background Bands)
            # We add these first so the line draws ON TOP
            fig.add_hrect(y0=36, y1=37, fillcolor="green", opacity=0.1, line_width=0, annotation_text=t("Optimal"))
            fig.add_hrect(y0=38.5, y1=42.0, fillcolor="red", opacity=0.1, line_width=0, annotation_text=t("Heat Stress"))

            # 3. Core Temperature (Main Line)
            fig.add_trace(go.Scatter(
                x=x_data, 
                y=thermal_df['core_temp'],
                name=t("Core Temp (°C)"),
                line=dict(color='firebrick', width=3),
                yaxis='y1'
            ))
            
            # Layout
            fig.update_layout(
                title=t("Body Core Temperature"),
                xaxis=dict(title=x_label),
                # Left Axis: Temperature
                yaxis=dict(
                    title=t("Core Temperature (°C)"), 
                    range=[35.5, 40.0],
                    showgrid=True
                ),
                # Right Axis: Elevation
                yaxis2=dict(
                    title=t("Elevation (m)"), 
                    overlaying='y', 
                    side='right', 
                    showgrid=False
                ),
                hovermode="x unified",
                template="plotly_white",
                height=500
            )
            
            st.plotly_chart(tidy(fig), use_container_width=True)
            
            # --- METRICS ---
            max_core = thermal_df['core_temp'].max()
            avg_loss = thermal_df['heat_lost_W'].mean()
            avg_core = thermal_df['core_temp'].mean()

            m1, m2, m3, m4 = st.columns(4)
            m1.metric(t("Avg Core Temp"), f"{avg_core:.1f}°C", delta=f"{avg_core-36.5:.1f}°C")
            m2.metric(t("Peak Core Temp"), f"{max_core:.1f}°C", delta=f"{max_core-36.5:.1f}°C")
            m3.metric(t("Avg Heat Loss"), f"{int(avg_loss)} W")
            
            if max_core > 38.5:
                m4.error(t("⚠️ High Heat Strain"))
            elif max_core < 36.2:
                m4.warning(t("❄️ Cooling Detected"))
            else:
                m4.success(t("✅ Thermally Balanced"))
