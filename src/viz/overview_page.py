"""
Dashboard: the rider's state at a glance. A greeting with today's form, then cards: form, this week, the goal
countdown, the year so far, the fitness chart, the last ride, weekly volume, how you're evolving, a year calendar and
best powers. Everything comes from stored rides (src/analysis/overview.py); the cards link to the pages with detail.

The cards are HTML styled with colours mixed from the text colour, so they work in light and dark mode.
"""
import html
import io

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.analysis import overview as ov
from src.analysis import training_load as tl
from src.analysis.labels import dur_label, form_status
from src.data.cached import (compute_pmc, get_power_records, get_ride_stats, get_user_data, get_user_tss_history,
                             get_work_records, get_zone_rows)
from src.data.db import get_ride_file, set_user_goal
from src.viz import training_plots as tp
from src.viz.formatting import format_duration
from src.viz.gallery import GALLERY_KEY, ride_title
from src.viz.theme import ACCENT
from src.i18n import fdate, mark, t, tr

OK, WARN, BAD = "#16A34A", "#D97706", "#DC2626"
_EDGE = "color-mix(in srgb, currentColor 14%, transparent)"
_FILL = "color-mix(in srgb, currentColor 4%, transparent)"
_MUTED = "color-mix(in srgb, currentColor 62%, transparent)"
LEVEL_COLOR = {'warning': BAD, 'caution': WARN, 'good': OK, 'neutral': _MUTED}

CSS = f"""
<style>
.btd-date {{ font-size: .85rem; opacity: .7; letter-spacing: .01em; }}
.btd-h1 {{ font-size: clamp(1.6rem, 2.6vw, 2.4rem); font-weight: 600; letter-spacing: -.03em; line-height: 1.1;
          margin: .25rem 0 .4rem; }}
.btd-h1 em {{ font-style: normal; color: {ACCENT}; }}
.btd-facts {{ font-size: .95rem; opacity: .82; margin-bottom: .9rem; }}
.btd-facts i {{ font-style: normal; opacity: .45; margin: 0 .55rem; }}
.btd-card {{ border: 1px solid {_EDGE}; background: {_FILL}; border-radius: 18px; padding: 14px 16px;
            min-height: 178px; display: flex; flex-direction: column; }}
.btd-card header {{ display: flex; justify-content: space-between; align-items: center; gap: 8px; min-height: 24px; }}
.btd-card h4 {{ font-size: .85rem; font-weight: 600; margin: 0; padding: 0; }}
.btd-pill {{ font-size: .72rem; font-weight: 600; padding: 0 9px; height: 22px; display: inline-flex; align-items: center;
            gap: 6px; border-radius: 11px; border: 1px solid {_EDGE}; white-space: nowrap; }}
.btd-pill i {{ width: 7px; height: 7px; border-radius: 50%; display: inline-block; }}
.btd-big {{ font-size: 2.5rem; font-weight: 300; letter-spacing: -.04em; line-height: 1; margin-top: 12px;
           white-space: nowrap; }}
.btd-big small {{ font-size: .9rem; font-weight: 400; letter-spacing: 0; opacity: .72; margin-left: 5px; }}
.btd-sub {{ font-size: .82rem; opacity: .8; margin-top: 6px; line-height: 1.45; }}
.btd-foot {{ font-size: .76rem; opacity: .72; margin-top: auto; padding-top: 10px; line-height: 1.35; }}
.btd-up {{ color: {OK}; }} .btd-down {{ color: {BAD}; }}
.btd-phases {{ display: flex; gap: 3px; margin-top: 12px; }}
.btd-phases div {{ flex: 1; text-align: center; font-size: .66rem; opacity: .55; }}
.btd-phases div b {{ display: block; height: 6px; border-radius: 3px; background: {_EDGE}; margin-bottom: 4px; }}
.btd-phases div.on {{ opacity: 1; font-weight: 600; }}
.btd-phases div.on b {{ background: {ACCENT}; }}
.btd-phases div.done b {{ background: color-mix(in srgb, {ACCENT} 40%, transparent); }}
.btd-kv {{ display: grid; grid-template-columns: 1fr auto; gap: 5px 12px; font-size: .85rem; margin-top: 10px; }}
.btd-kv span {{ opacity: .75; }} .btd-kv b {{ font-weight: 600; text-align: right; }}
.btd-find {{ display: grid; grid-template-columns: 9px 1fr; gap: 9px; align-items: start; font-size: .86rem;
            padding: 7px 0; border-top: 1px solid {_EDGE}; line-height: 1.4; }}
.btd-find:first-of-type {{ border-top: 0; }}
.btd-find i {{ width: 8px; height: 8px; border-radius: 50%; margin-top: 6px; }}
table.btd-tb {{ width: 100%; border-collapse: collapse; font-size: .84rem; margin-top: 8px; }}
.btd-tb th {{ font-weight: 600; font-size: .72rem; opacity: .65; text-align: right; padding: 0 0 6px 8px; }}
.btd-tb th:first-child, .btd-tb td:first-child {{ text-align: left; padding-left: 0; }}
.btd-tb td {{ padding: 6px 0 6px 8px; text-align: right; border-top: 1px solid {_EDGE}; white-space: nowrap; }}
.btd-bar {{ height: 6px; border-radius: 3px; background: {_EDGE}; overflow: hidden; margin-top: 3px; }}
.btd-bar b {{ display: block; height: 100%; background: {ACCENT}; border-radius: 3px; }}
</style>
"""


# --- small HTML helpers -----------------------------------------------------------------------------------------

def _e(text):
    return html.escape(str(text))


def _pill(text, color=None):
    dot = f'<i style="background:{color}"></i>' if color else ""
    return f'<span class="btd-pill">{dot}{_e(text)}</span>'


def _card(title, body, pill="", foot=""):
    foot = f'<div class="btd-foot">{foot}</div>' if foot else ""
    return (f'<div class="btd-card"><header><h4>{_e(title)}</h4>{pill}</header>{body}{foot}</div>')


def _num(v, spec=".0f", unit=""):
    return "–" if v is None or pd.isna(v) else f"{v:{spec}}{unit}"


def _delta(now, before, spec=".1f", unit=""):
    """'+2.1 h' in green or '−1.0 h' in red; empty when there is nothing to compare with."""
    if before is None or now is None:
        return ""
    d = now - before
    if abs(d) < 1e-9:
        return f"±0{unit}"
    cls = "btd-up" if d > 0 else "btd-down"
    return f'<span class="{cls}">{d:+{spec}}{unit}</span>'


def _form_color(tsb):
    if tsb is None or pd.isna(tsb):
        return None
    if tsb < -30:
        return BAD
    if tsb < -10:
        return WARN
    return OK


def _greeting(now):
    h = now.hour
    return t("Good morning") if h < 12 else (t("Good afternoon") if h < 20 else t("Good evening"))


def _theme():
    try:
        return st.context.theme.type or 'light'
    except Exception:
        return 'light'


def _plot(fig, height):
    fig.update_layout(height=height, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})


# --- page -------------------------------------------------------------------------------------------------------

def render_overview(user_name):
    if not user_name:
        st.warning(t("Please select a user in the sidebar."))
        return
    user = get_user_data(user_name)
    if not user:
        st.error(t("User data not found."))
        return
    now = pd.Timestamp.now()
    today = now.normalize()
    mode = _theme()
    year_start = pd.Timestamp(year=today.year - 1, month=1, day=1)      # last year too, for "ahead of last year"
    stats = get_ride_stats(user_name, year_start, today)
    pmc = compute_pmc(get_user_tss_history(user_name), today=today)
    st.markdown(CSS, unsafe_allow_html=True)

    if stats.empty and pmc.empty:
        from src.viz import theme
        _header(user, now, None, None, None, None)
        theme.welcome(has_user=True)
        st.caption(t("Once you have rides, this page shows your form, week, year and best powers."))
        return

    week = ov.this_week(stats, today)
    yr = ov.year(stats, today)
    goal = ov.goal_countdown(user.get('goal_date'), today)
    load = pmc.loc[:today].iloc[-1] if not pmc.empty else None
    _header(user, now, load, week, yr, goal)

    c = st.columns(4)
    with c[0]:
        st.markdown(_form_card(pmc, load, today), unsafe_allow_html=True)
    with c[1]:
        st.markdown(_week_card(week), unsafe_allow_html=True)
    with c[2]:
        st.markdown(_goal_card(user, goal), unsafe_allow_html=True)
        _goal_editor(user_name, user)
    with c[3]:
        st.markdown(_year_card(yr), unsafe_allow_html=True)

    left, right = st.columns([2.2, 1])
    with left, st.container(border=True):
        _fitness_chart(pmc, today, mode)
    with right:
        _last_ride(user_name, stats)

    left, right = st.columns(2)
    with left, st.container(border=True):
        _weekly_chart(stats, today, mode)
    with right, st.container(border=True):
        _evolution(user_name, today, pmc, stats)

    left, right = st.columns([2.2, 1])
    with left, st.container(border=True):
        _calendar(stats, today, mode)
    with right, st.container(border=True):
        _bests(user_name, user, today)


def _header(user, now, load, week, yr, goal):
    name = (user.get('name') or "").split(" ")[0]
    if load is not None:
        status = form_status(load['TSB']) or ""
        status = status.replace("✅ ", "").replace("⚠️ ", "")
        line = t("{greeting}, {name}. Form is <em>{status}</em>", greeting=_greeting(now), name=_e(name),
                 status=_e(status.lower()))
    else:
        line = t("{greeting}, {name}.", greeting=_greeting(now), name=_e(name))
    if goal:
        label = user.get('goal_name') or t("your goal")
        line += t(", <em>{days}</em> days to {goal}.", days=goal['days'], goal=_e(label))
    elif load is not None:
        line += "."
    facts = []
    if load is not None:
        facts.append(t("Fitness {ctl:.0f}", ctl=load['CTL']))
    if week:
        facts.append(t("{n} rides this week", n=week['now']['rides']) if week['now']['rides'] != 1
                     else t("1 ride this week"))
    if yr:
        facts.append(t("{km:,.0f} km in {year}", km=yr['km'], year=yr['year']))
    st.markdown(f'<div class="btd-date">{_e(fdate(now, "%A %d %B %Y"))}</div><div class="btd-h1">{line}</div>'
                f'<div class="btd-facts">{"<i>·</i>".join(facts)}</div>', unsafe_allow_html=True)


def _form_card(pmc, load, today):
    if load is None:
        return _card(t("Form"), f'<div class="btd-sub">{t("No rides with TSS yet.")}</div>')
    tsb = load['TSB']
    ramp = tl.ramp_rate(pmc).loc[:today]
    ramp_now = ramp.iloc[-1] if len(ramp) else None
    status = form_status(tsb) or ""
    body = (f'<div class="btd-big">{tsb:+.0f}<small>TSB</small></div>'
            f'<div class="btd-sub">{t("Fitness {ctl:.0f} · fatigue {atl:.0f}", ctl=load["CTL"], atl=load["ATL"])}</div>')
    foot = t("Fitness {ramp:+.1f} points in the last 7 days", ramp=ramp_now) if ramp_now is not None and \
        pd.notna(ramp_now) else ""
    return _card(t("Form"), body, _pill(status.replace("✅ ", "").replace("⚠️ ", ""), _form_color(tsb)), _e(foot))


def _week_card(week):
    now, before = week['now'], week['same_days_last_week']
    body = (f'<div class="btd-big">{now["hours"]:.1f}<small>h</small></div>'
            f'<div class="btd-sub">{t("{n} rides · {km:,.0f} km · {tss:.0f} TSS", n=now["rides"], km=now["km"], tss=now["tss"])}</div>')
    if before['rides'] or now['rides']:
        foot = t("{delta} vs last week by this day ({h:.1f} h, full week {full:.1f} h)",
                 delta=_delta(now['hours'], before['hours'], ".1f", " h"), h=before['hours'],
                 full=week['last_week']['hours'])
    else:
        foot = t("No riding this week or last.")
    return _card(t("This week"), body, _pill(fdate(week['start'], "%d %b") + " →"), foot)


def _goal_card(user, goal):
    if not goal:
        past = user.get('goal_date')
        sub = t("Your goal on {date} has passed. Set the next one.", date=fdate(pd.Timestamp(past), "%d %b %Y")) \
            if past else t("Set an event and a date to count down to it and see your training phase.")
        return _card(t("Goal"), f'<div class="btd-big">–</div><div class="btd-sub">{_e(sub)}</div>')
    name = user.get('goal_name') or t("Goal")
    order = [p['name'] for p in goal['phases']]
    here = order.index(goal['phase'])
    segs = "".join(f'<div class="{"on" if i == here else ("done" if i < here else "")}"><b></b>{_e(tr(n))}</div>'
                   for i, n in enumerate(order))
    weeks = t("{w:.0f} weeks", w=goal['weeks']) if goal['days'] >= 14 else t("this week") if goal['days'] < 7 \
        else t("next week")
    body = (f'<div class="btd-big">{goal["days"]}<small>{t("days")}</small></div>'
            f'<div class="btd-sub"><b>{_e(name)}</b> · {_e(fdate(goal["date"], "%a %d %b %Y"))} · {_e(weeks)}</div>'
            f'<div class="btd-phases">{segs}</div>')
    return _card(t("Goal"), body, _pill(tr(goal['phase']), ACCENT))


def _goal_editor(user_name, user):
    with st.popover(t("🎯 Set goal"), use_container_width=True):
        with st.form(f"goal_{user_name}"):
            name = st.text_input(t("Event"), value=user.get('goal_name') or "", max_chars=80,
                                 placeholder=t("e.g. Quebrantahuesos"))
            first = pd.Timestamp.today().date()
            current = pd.Timestamp(user['goal_date']).date() if user.get('goal_date') else None
            if current is not None and current < first:                # a past goal: start empty, not below the minimum
                current = None
            date = st.date_input(t("Date"), value=current, min_value=first, format="DD/MM/YYYY")
            a, b = st.columns(2)
            if a.form_submit_button(t("Save"), type="primary"):
                if date and set_user_goal(user_name, name, date):
                    st.rerun()
                st.error(t("Pick a date for the event."))
            if b.form_submit_button(t("Clear goal")):
                set_user_goal(user_name, None, None)
                st.rerun()
        st.caption(t("The phases count back from the event: the last 2 weeks taper, the 3 before sharpen, the 6 "
                     "before build, everything earlier is base."))


def _year_card(yr):
    body = (f'<div class="btd-big">{yr["km"]:,.0f}<small>km</small></div>'
            f'<div class="btd-sub">{t("{n} rides · {h:.0f} h · {elev:,.0f} m climbed", n=yr["rides"], h=yr["hours"], elev=yr["elev"])}</div>')
    bits = []
    if yr['last_year_km']:
        bits.append(t("{delta} vs {year} at this date", delta=_delta(yr['km'], yr['last_year_km'], ",.0f", " km"),
                      year=yr['year'] - 1))
    if yr['streak_now'] >= 2:
        bits.append(t("{n}-day streak going", n=yr['streak_now']))
    elif yr['streak'] >= 2:
        bits.append(t("Longest streak {n} days", n=yr['streak']))
    return _card(str(yr['year']), body, _pill(t("{n} active days", n=yr['active_days'])), " · ".join(bits))


def _fitness_chart(pmc, today, mode):
    if pmc.empty:
        st.caption(t("No rides with TSS yet."))
        return
    view = pmc.loc[today - pd.Timedelta(days=120):]
    fig = tp.plot_training_load(view, today, mode)
    fig.update_layout(title=t("Fitness, fatigue and form · last 4 months"), margin=dict(t=70, b=20, l=10, r=10))
    _plot(fig, 330)


def _open_ride(user_name, ride_id):
    """Button callback (runs before the page is drawn, so it may switch the navigation)."""
    name, content = get_ride_file(user_name, ride_id)
    if content is None:
        st.session_state["overview_missing_file"] = True
        return
    f = io.BytesIO(content)
    f.name = name
    st.session_state[GALLERY_KEY] = f
    st.session_state["nav_top"] = "Analyze Upload"


def _last_ride(user_name, stats):
    r = ov.last_ride(stats)
    if r is None:
        st.markdown(_card(t("Last ride"), f'<div class="btd-sub">{t("No rides yet.")}</div>'), unsafe_allow_html=True)
        return
    moving = r.get('moving_s') or r.get('duration_s')
    rows = [(t("Distance"), _num(r.get('distance_km'), ".1f", " km")),
            (t("Moving time"), format_duration(int(moving)) if moving else "–"),
            (t("Climbing"), _num(r.get('elevation_m'), ",.0f", " m")),
            (t("Normalized power"), _num(r.get('norm_power'), ".0f", " W")),
            (t("Average HR"), _num(r.get('avg_hr'), ".0f", " bpm")),
            (t("TSS"), _num(r.get('tss'), ".0f")),
            (t("Intensity factor"), _num(r.get('if_factor'), ".2f")),
            (t("Decoupling"), _num(r.get('decoupling_pct'), ".1f", " %"))]
    kv = "".join(f"<span>{_e(k)}</span><b>{_e(v)}</b>" for k, v in rows)
    body = (f'<div class="btd-sub"><b>{_e(ride_title(r.get("filename")))}</b><br>'
            f'{_e(fdate(pd.Timestamp(r["date"]), "%a %d %b · %H:%M"))}</div><div class="btd-kv">{kv}</div>')
    st.markdown(_card(t("Last ride"), body), unsafe_allow_html=True)
    if r.get('ride_id') is not None:
        st.button(t("Open ride"), key="overview_open_last", use_container_width=True,
                  on_click=_open_ride, args=(user_name, int(r['ride_id'])))
    if st.session_state.pop("overview_missing_file", False):
        st.error(t("The stored file for this ride is missing."))


WEEKLY_MEASURES = {"hours": (mark("Hours"), "h", ".1f"), "km": (mark("Distance"), "km", ",.0f"),
                   "tss": (mark("TSS"), "", ".0f")}


def _weekly_chart(stats, today, mode):
    pal = tp.palette(mode)
    measure = st.radio(t("Weekly volume"), list(WEEKLY_MEASURES), horizontal=True, key="overview_weekly",
                       format_func=lambda k: tr(WEEKLY_MEASURES[k][0]))
    label, unit, spec = WEEKLY_MEASURES[measure]
    wk = ov.weekly(stats, today, weeks=16)
    current = wk['week'] == ov.week_start(today)
    fig = go.Figure(go.Bar(
        x=wk['week'], y=wk[measure], marker=dict(color=ACCENT, opacity=[0.45 if c else 0.9 for c in current],
                                                  cornerradius=4),
        customdata=wk[['rides']].to_numpy(),
        hovertemplate=t("Week of %{x|%d %b}") + f"<br>%{{y:{spec}}} {unit}<br>" + t("%{customdata[0]} rides") +
        "<extra></extra>"))
    avg = wk.loc[~current, measure].tail(4).mean()
    if pd.notna(avg) and avg > 0:
        fig.add_hline(y=avg, line=dict(color=pal['muted'], width=1, dash='dot'),
                      annotation_text=t("4-week average"), annotation_position="top left",
                      annotation_font=dict(size=11, color=pal['muted']))
    fig.update_layout(margin=dict(t=10, b=20, l=10, r=10), bargap=0.3, showlegend=False,
                      yaxis_title=f"{tr(label)}{' (' + unit + ')' if unit else ''}")
    fig.update_xaxes(showgrid=False, tickformat="%d %b")
    fig.update_yaxes(gridcolor=pal['grid'], zeroline=False)
    _plot(fig, 270)
    st.caption(t("Last 16 weeks; the light bar is this week so far."))


def _evolution(user_name, today, pmc, stats):
    from src.analysis import insights
    st.markdown(f"**{t('How you are evolving')}** · " + t("last 7 days against the 7 before"))
    prev_start = today - pd.Timedelta(days=13)
    found = insights.evolution(today, 7, pmc=pmc, stats=stats, records=get_power_records(user_name),
                               zone_rows=get_zone_rows(user_name, 'power', prev_start, today),
                               work_records=get_work_records(user_name, prev_start, today))
    st.caption(insights.headline(found))
    order = {'warning': 0, 'caution': 1, 'good': 2, 'neutral': 3}
    items = sorted(found, key=lambda f: order.get(f.level, 9))[:6]
    rows = "".join(f'<div class="btd-find"><i style="background:{LEVEL_COLOR.get(f.level, _MUTED)}"></i>'
                   f'<div>{_e(f.text)}</div></div>' for f in items)
    if rows:
        st.markdown(rows, unsafe_allow_html=True)
    if len(found) > len(items):
        st.caption(t("{n} more in Training → How you're evolving.", n=len(found) - len(items)))


def _calendar(stats, today, mode):
    """GitHub-style year: one square per day, darker for longer rides."""
    pal = tp.palette(mode)
    start = ov.week_start(today - pd.Timedelta(days=364))
    mins = ov.daily_minutes(stats, start, today)
    weeks = sorted({ov.week_start(d) for d in mins.index})
    z, text = [[None] * len(weeks) for _ in range(7)], [[""] * len(weeks) for _ in range(7)]
    col = {w: i for i, w in enumerate(weeks)}
    for d, m in mins.items():
        z[d.weekday()][col[ov.week_start(d)]] = m
        text[d.weekday()][col[ov.week_start(d)]] = (f"{fdate(d, '%a %d %b %Y')}<br>" +
                                                    (format_duration(int(m * 60)) if m else t("rest day")))
    top = max(float(mins.quantile(0.95)) if (mins > 0).any() else 60.0, 60.0)
    empty = "rgba(127,127,127,0.13)"
    scale = [[0.0, empty], [0.0001, empty], [0.0002, "#FFD9C7"], [0.5, "#FF8A5B"], [1.0, "#B83A0B"]]
    days = [t("Mon"), t("Tue"), t("Wed"), t("Thu"), t("Fri"), t("Sat"), t("Sun")]
    fig = go.Figure(go.Heatmap(z=z, x=weeks, y=days, text=text, hovertemplate="%{text}<extra></extra>",
                               colorscale=scale, zmin=0, zmax=top, xgap=3, ygap=3, showscale=False))
    fig.update_yaxes(autorange="reversed", showgrid=False, tickvals=[days[0], days[2], days[4], days[6]])
    fig.update_xaxes(showgrid=False, tickformat="%b", dtick="M1")
    fig.update_layout(margin=dict(t=10, b=10, l=10, r=10))
    active = int((mins > 0).sum())
    st.markdown(f"**{t('Last 12 months')}** · " + t("{n} riding days", n=active))
    _plot(fig, 190)
    st.caption(t("Each square is a day; darker means longer riding. Scale tops out at {m:.0f} min.", m=top))


def _bests(user_name, user, today):
    bests = ov.power_bests(get_power_records(user_name), today)
    weight = user.get('weight') or None
    rows = []
    for b in bests:
        pct = (b['season'] / b['best'] * 100) if b['season'] and b['best'] else None
        bar = f'<div class="btd-bar"><b style="width:{min(pct, 100):.0f}%"></b></div>' if pct else ""
        wkg = f" · {b['season'] / weight:.1f} W/kg" if b['season'] and weight else ""
        rows.append(f"<tr><td>{_e(dur_label(b['duration']))}</td>"
                    f"<td>{_num(b['season'], '.0f', ' W')}{_e(wkg)}{bar}</td>"
                    f"<td>{_num(b['best'], '.0f', ' W')}</td></tr>")
    st.markdown(f"**{t('Best power')}**", unsafe_allow_html=True)
    st.markdown(f'<table class="btd-tb"><tr><th></th><th>{t("Last 90 days")}</th><th>{t("All time")}</th></tr>'
                f'{"".join(rows)}</table>', unsafe_allow_html=True)
    st.caption(t("The bar shows the last 90 days as a share of your all-time best."))
