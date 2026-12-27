"""Per-climb performance estimator: change weight, CdA, rolling resistance and power, see the time."""
import numpy as np
import pandas as pd
import streamlit as st

from src.physics import climb_model as cm
from src.physics.aerodyn import ASSUMED_CDA, WIND_HEIGHT_FACTOR, get_air_density, get_avg_cda
from src.viz.formatting import format_duration
from src.i18n import t, mark, tr

BIKE_MASS_KG = 8.0                # same bike weight the ride analysis assumes
DEFAULT_CRR = 0.005               # same as the ride analysis
DEFAULT_CDA = ASSUMED_CDA          # upright on the hoods; used when the ride has no usable CdA estimate
EFFICIENCY = 0.97                 # 3 % drivetrain loss, as in the ride analysis
COMPASS = ("N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW")


def compass_point(deg):
    return COMPASS[int(round((deg % 360) / 22.5)) % 16]


def _circular_mean(deg):
    r = np.radians(pd.to_numeric(deg, errors='coerce').dropna())
    return float(np.degrees(np.arctan2(np.sin(r).mean(), np.cos(r).mean())) % 360) if len(r) else None


def climb_baseline(df, climb, settings):
    """Inputs that reproduce how the climb was ridden: the profile, power, mass, CdA, Crr, air density."""
    seg = df.loc[climb['start_idx']:climb['end_idx']]
    ele_col = 'ele_smooth' if 'ele_smooth' in seg.columns else 'ele'
    lengths, grades = cm.climb_profile(seg['dist_m'], seg[ele_col])
    power = float(seg['power'].fillna(0).mean()) if 'power' in seg.columns and seg['power'].notna().any() else None
    cda = df.attrs.get('cda_est')
    if cda is None:
        cda = get_avg_cda(df['cda']) if 'cda' in df.columns else np.nan
    times = seg['time']
    bearings = (cm.step_bearings(seg['dist_m'], seg['bearing'], lengths)
                if 'bearing' in seg.columns and seg['bearing'].notna().sum() >= 2 else None)
    wind_ms = (float(seg['wind_speed'].mean()) if 'wind_speed' in seg.columns and seg['wind_speed'].notna().any()
               else None)
    wind_from = _circular_mean(seg['wind_deg']) if 'wind_deg' in seg.columns else None
    return {
        'lengths': lengths, 'grades': grades, 'bearings': bearings,
        'heading': _circular_mean(pd.Series(bearings)) if bearings is not None else None,
        'wind_ms': wind_ms if wind_from is not None else None, 'wind_from': wind_from,
        'actual_s': float((times.iloc[-1] - times.iloc[0]).total_seconds()) if len(times) > 1 else None,
        'power': power,
        'bike_mass': float(settings.get('bike_mass') or BIKE_MASS_KG),
        'mass': float(settings['weight']) + float(settings.get('bike_mass') or BIKE_MASS_KG),
        'cda': float(cda) if pd.notna(cda) and 0.15 <= cda <= 0.6 else DEFAULT_CDA,
        'crr': float(settings.get('crr') or DEFAULT_CRR),
        'rho': float(get_air_density(float(seg[ele_col].mean()),
                                     seg['temp_c'].mean() if 'temp_c' in seg.columns and seg['temp_c'].notna().any() else None,
                                     seg['relative_humidity'].mean() if 'relative_humidity' in seg.columns and seg['relative_humidity'].notna().any() else 0.0,
                                     pressure_pa=seg['pressure'].mean() * 100.0 if 'pressure' in seg.columns and seg['pressure'].notna().any() else None)),
    }


def _mmss(seconds):
    return format_duration(int(round(seconds)))


def _delta(seconds):
    sign = "-" if seconds < 0 else "+"
    s = int(round(abs(seconds)))
    return f"{sign}{s // 60}:{s % 60:02d}"


def _wind_inputs(base, k):
    """Wind speed and direction for the scenario; returns the head-wind component per step (or None)."""
    if base['bearings'] is None:
        st.caption(t("No GPS track on this climb, so its direction (and the wind's effect) is unknown."))
        return None
    c = st.columns([1, 1, 2])
    default_kmh = round((base['wind_ms'] or 0.0) * 3.6)
    kmh = c[0].number_input(t("Wind (km/h)"), 0, 100, int(default_kmh), 1, key=k("wind_kmh"),
                            help=t("As weather forecasts give it, at 10 m; the model uses 70 % of it at rider "
                                   "height. Default: the ride's weather."))
    default_from = compass_point(base['wind_from']) if base['wind_from'] is not None else "N"
    frm = c[1].selectbox(t("Blowing from"), COMPASS, index=COMPASS.index(default_from), key=k("wind_from"),
                         help=t("Where the wind comes FROM, as in forecasts: a north wind blows from the north."))
    if base['heading'] is not None:
        c[2].caption(t("This climb heads mostly **{dir}** ({deg:.0f}°): a wind from that direction is a head wind.",
                       dir=compass_point(base['heading']), deg=base['heading']))
    if not kmh:
        return None
    return cm.head_wind(base['bearings'], kmh / 3.6 * WIND_HEIGHT_FACTOR, COMPASS.index(frm) * 22.5)


def render_climb_estimator(df, climb, index, settings, ride_id):
    base = climb_baseline(df, climb, settings)
    if len(base['lengths']) == 0:
        st.caption(t("This climb is too short to model."))
        return
    k = lambda name: f"clb_{ride_id}_{index}_{name}"          # per ride and climb, so values don't leak
    default_power = min(1500.0, max(20.0, base['power'] if base['power'] else float(settings.get('ftp') or 200) * 0.85))
    eff = EFFICIENCY

    st.markdown(t("**⏱️ Performance estimator**"))
    st.caption(t("What would this climb take with a different weight, aerodynamics or power? Steady-state model "
               "on the climb's gradient profile, with an optional steady wind. The *as ridden* line applies the model "
               "to what you actually did (with the ride's weather wind, if any), so you can see how close it gets."))
    mode = st.radio(t("Estimate"), [mark("Time for a power"), mark("Power for a target time")], horizontal=True,
                    key=k("mode"), format_func=tr)

    c = st.columns(5)
    mass = c[0].number_input(t("System weight (kg)"), 30.0, 200.0, min(200.0, max(30.0, round(base['mass'], 1))), 0.5, key=k("mass"),
                             help=t("Rider + bike + clothing + bottles. Default: your profile weight + the bike chosen for this ride (8 kg if none)."))
    cda = c[1].number_input(t("CdA estimate (m²)"), 0.15, 0.70, round(base['cda'], 3), 0.005, format="%.3f", key=k("cda"),
                            help=t("Default: this ride's estimated CdA if it had one, else 0.32 (an estimate, see the aero tab). "
                                 "Climbing at low speed, so it matters less than weight."))
    crr = c[2].number_input(t("Rolling resistance (Crr)"), 0.001, 0.020, base['crr'], 0.0005, format="%.4f",
                            key=k("crr"), help=t("0.003–0.004 good road tyres, 0.005 typical, 0.008+ rough or gravel."))
    rho = c[3].number_input(t("Air density (kg/m³)"), 0.7, 1.4, min(1.4, max(0.7, round(base['rho'], 3))), 0.01, format="%.3f",
                            key=k("rho"), help=t("From the climb's altitude; lower at altitude and in the heat."))

    wind = _wind_inputs(base, k)
    ridden_wind = cm.head_wind(base['bearings'], (base['wind_ms'] or 0) * WIND_HEIGHT_FACTOR, base['wind_from'] or 0)

    if mode == "Time for a power":
        power = c[4].number_input(t("Power (W)"), 20, 1500, int(round(default_power)), 5, key=k("power"),
                                  help=t("Default: your average power over the climb (zeros included).")
                                  if base['power'] else t("No power data on this ride: defaults to 85 % of FTP."))
        scenario = cm.climb_time(base['lengths'], base['grades'], power, mass, cda, crr, rho, eff, wind)
        s_time = scenario['time_s']
    else:
        target_min = c[4].number_input(t("Target time (min)"), 1.0, 600.0,
                                       min(600.0, max(1.0, round((base['actual_s'] or 1200) / 60, 1))), 0.5, key=k("target"))
        power = cm.power_for_time(base['lengths'], base['grades'], target_min * 60, mass, cda, crr, rho, eff, wind=wind)
        if power is None:
            st.warning(t("That time can't be reached with these settings (it needs under 20 W or over 1500 W)."))
            return
        scenario = cm.climb_time(base['lengths'], base['grades'], power, mass, cda, crr, rho, eff, wind)
        s_time = scenario['time_s']

    asridden = None
    if base['power']:
        asridden = cm.climb_time(base['lengths'], base['grades'], base['power'], base['mass'], base['cda'],
                                 base['crr'], base['rho'], eff, ridden_wind)

    m = st.columns(4)
    m[0].metric(t("Actual time"), _mmss(base['actual_s']) if base['actual_s'] else t("N/A"),
                help=t("Elapsed time on the climb, stops included."))
    if asridden:
        m[1].metric(t("Model, as ridden"), _mmss(asridden['time_s']),
                    delta=t("{delta} vs actual", delta=_delta(asridden['time_s'] - base['actual_s'])) if base['actual_s'] else None,
                    delta_color="off", help=t("The model with your actual power and the ride's weight, CdA and Crr."))
    m[2].metric(t("Scenario"), _mmss(s_time),
                delta=t("{delta} vs as ridden", delta=_delta(s_time - asridden['time_s'])) if asridden else None,
                delta_color="inverse")
    m[3].metric(t("Power needed") if mode != "Time for a power" else t("Avg speed"),
                f"{power:.0f} W ({power / max(mass - base['bike_mass'], 1):.2f} W/kg)" if mode != "Time for a power"
                else f"{scenario['avg_speed_kmh']:.1f} km/h",
                help=t("W/kg uses system weight minus the bike.") if mode != "Time for a power" else None)
    if wind is not None:
        still = cm.climb_time(base['lengths'], base['grades'], power, mass, cda, crr, rho, eff)['time_s']
        effect = s_time - still
        st.markdown(t("💨 **Wind effect: {delta}** against still air ({kind}).", delta=_delta(effect),
                      kind=t("it slows you") if effect > 0.5 else t("it helps you") if effect < -0.5
                      else t("about neutral")))
    st.caption(f"VAM {scenario['vam_m_h']:.0f} m/h · {power / max(mass - base['bike_mass'], 1):.2f} W/kg"
               + (t(" · Model and actual differ because of wind, surface, drafting, pacing and gradient noise.")
                  if asridden else ""))

    # What each change is worth at the chosen scenario
    if mode == "Time for a power":
        def time_with(**kw):
            a = dict(power_w=power, mass_kg=mass, cda=cda, crr=crr)
            a.update(kw)
            return cm.climb_time(base['lengths'], base['grades'], a['power_w'], a['mass_kg'], a['cda'], a['crr'],
                                 rho, eff, wind)['time_s']
        rows = [(t("−1 kg system weight"), time_with(mass_kg=mass - 1) - s_time),
                (t("−0.01 m² CdA"), time_with(cda=max(cda - 0.01, 0.05)) - s_time),
                (t("−0.001 Crr"), time_with(crr=max(crr - 0.001, 0.0005)) - s_time),
                ("+10 W", time_with(power_w=power + 10) - s_time)]
        st.dataframe(pd.DataFrame({t("Change"): [r[0] for r in rows],
                                   t("Time"): [f"{r[1]:+.0f} s" for r in rows]}),
                     hide_index=True, use_container_width=True)
    if st.button(t("Reset to ride values"), key=k("reset")):
        for name in ("mass", "cda", "crr", "rho", "power", "target", "wind_kmh", "wind_from"):
            st.session_state.pop(k(name), None)
        st.rerun()
