"""
Numbers for the Dashboard page: this week against last week, the year so far, a countdown to the rider's goal event,
best powers this season against all time, and the last ride. Plain pandas on stored data, nothing is estimated.

Weeks start on Monday. `stats` is get_ride_stats() (one row per ride, local dates); `records` is get_power_records().
"""
import pandas as pd

from src.i18n import mark

BEST_DURATIONS = (5, 60, 300, 1200)
SEASON_DAYS = 90
# Phases counted back from the goal date (weeks): the last 2 are the taper, the 3 before sharpen, the 6 before build.
TAPER_WEEKS, SHARPEN_WEEKS, BUILD_WEEKS = 2, 3, 6
PHASES = (mark("Base"), mark("Build"), mark("Sharpen"), mark("Taper"))


def _day(ts):
    return pd.Timestamp(ts).normalize()


def week_start(day):
    day = _day(day)
    return day - pd.Timedelta(days=day.weekday())


def _sum(df, col):
    return float(df[col].fillna(0).sum()) if col in df and len(df) else 0.0


def _hours(df):
    """Moving time where known, otherwise elapsed time."""
    if df is None or df.empty:
        return 0.0
    secs = df['moving_s'].where(df['moving_s'].notna(), df.get('duration_s')) if 'moving_s' in df else df['duration_s']
    return float(secs.fillna(0).sum()) / 3600.0


def totals(df):
    return {'rides': int(len(df)) if df is not None else 0, 'hours': _hours(df), 'km': _sum(df, 'distance_km'),
            'elev': _sum(df, 'elevation_m'), 'tss': _sum(df, 'tss'), 'kj': _sum(df, 'kj')}


def _between(stats, start, end):
    """Rides with start <= day <= end."""
    if stats is None or stats.empty:
        return pd.DataFrame(columns=['date'])
    days = pd.to_datetime(stats['date']).dt.normalize()
    return stats[(days >= start) & (days <= end)]


def this_week(stats, today):
    """Totals of this week so far and of the same days of last week (a fair comparison on a Wednesday)."""
    today = _day(today)
    start = week_start(today)
    now = totals(_between(stats, start, today))
    prev = totals(_between(stats, start - pd.Timedelta(days=7), today - pd.Timedelta(days=7)))
    full_prev = totals(_between(stats, start - pd.Timedelta(days=7), start - pd.Timedelta(days=1)))
    return {'start': start, 'now': now, 'same_days_last_week': prev, 'last_week': full_prev}


def weekly(stats, today, weeks=16):
    """One row per week (oldest first), weeks with no riding included: week, rides, hours, km, elev, tss."""
    today = _day(today)
    first = week_start(today) - pd.Timedelta(weeks=weeks - 1)
    index = pd.date_range(first, week_start(today), freq='7D')
    rows = []
    for wk in index:
        rows.append({'week': wk, **totals(_between(stats, wk, wk + pd.Timedelta(days=6)))})
    return pd.DataFrame(rows)


def _streak(days):
    """Longest run of consecutive riding days: (length, first day, last day)."""
    best, cur, start, best_span = 0, 0, None, (None, None)
    prev = None
    for d in sorted(days):
        if prev is not None and (d - prev).days == 1:
            cur += 1
        else:
            cur, start = 1, d
        if cur > best:
            best, best_span = cur, (start, d)
        prev = d
    return best, best_span[0], best_span[1]


def current_streak(days, today):
    """Consecutive riding days ending today or yesterday (a rest day today doesn't break it yet)."""
    have = set(days)
    today = _day(today)
    d = today if today in have else today - pd.Timedelta(days=1)
    n = 0
    while d in have:
        n += 1
        d -= pd.Timedelta(days=1)
    return n


def daily_minutes(stats, start, end):
    """Minutes ridden per day between start and end, days without riding as 0 (a Series indexed by day)."""
    days = pd.date_range(_day(start), _day(end), freq='D')
    rides = _between(stats, _day(start), _day(end))
    if rides.empty:
        return pd.Series(0.0, index=days)
    secs = rides['moving_s'].where(rides['moving_s'].notna(), rides.get('duration_s')).fillna(0)
    per_day = secs.groupby(pd.to_datetime(rides['date']).dt.normalize()).sum() / 60.0
    return per_day.reindex(days, fill_value=0.0)


def year(stats, today):
    """The calendar year so far: totals, active days, longest streak, biggest week and the longest ride."""
    today = _day(today)
    start = pd.Timestamp(year=today.year, month=1, day=1)
    rides = _between(stats, start, today)
    out = totals(rides)
    days = sorted(set(pd.to_datetime(rides['date']).dt.normalize())) if len(rides) else []
    out['active_days'] = len(days)
    out['streak'], out['streak_from'], out['streak_to'] = _streak(days)
    out['streak_now'] = current_streak(days, today)
    out['year'] = today.year
    wk = weekly(stats, today, weeks=int((week_start(today) - week_start(start)).days / 7) + 1)
    wk = wk[wk['week'] >= week_start(start)]
    if len(wk) and wk['hours'].max() > 0:
        top = wk.loc[wk['hours'].idxmax()]
        out['big_week'] = {'week': top['week'], 'hours': top['hours'], 'km': top['km'], 'rides': int(top['rides'])}
    else:
        out['big_week'] = None
    if len(rides) and rides['distance_km'].notna().any():
        r = rides.loc[rides['distance_km'].idxmax()]
        out['longest'] = {'date': _day(r['date']), 'km': float(r['distance_km']),
                          'elev': float(r['elevation_m']) if pd.notna(r.get('elevation_m')) else None}
    else:
        out['longest'] = None
    # Same day last year, for "x km ahead of last year"
    try:
        last_year_today = today.replace(year=today.year - 1)
    except ValueError:                                          # 29 February
        last_year_today = today.replace(year=today.year - 1, day=28)
    out['last_year_km'] = totals(_between(stats, start.replace(year=today.year - 1), last_year_today))['km']
    return out


def goal_countdown(goal_date, today):
    """Days and weeks to the goal and the training phase today; None without a goal or when it has passed."""
    if not goal_date:
        return None
    try:
        goal = _day(goal_date)
    except (ValueError, TypeError):
        return None
    today = _day(today)
    days = (goal - today).days
    if days < 0:
        return None
    taper = goal - pd.Timedelta(weeks=TAPER_WEEKS)
    sharpen = taper - pd.Timedelta(weeks=SHARPEN_WEEKS)
    build = sharpen - pd.Timedelta(weeks=BUILD_WEEKS)
    bounds = [(PHASES[0], None, build - pd.Timedelta(days=1)), (PHASES[1], build, sharpen - pd.Timedelta(days=1)),
              (PHASES[2], sharpen, taper - pd.Timedelta(days=1)), (PHASES[3], taper, goal)]
    phase = next(name for name, lo, hi in bounds if (lo is None or today >= lo) and today <= hi)
    phases = [{'name': name, 'from': lo, 'to': hi} for name, lo, hi in bounds]
    return {'date': goal, 'days': days, 'weeks': days / 7.0, 'phase': phase, 'phases': phases}


def power_bests(records, today, durations=BEST_DURATIONS, season_days=SEASON_DAYS):
    """For each duration: best of the last `season_days` days and of all time, with dates (watts None if missing)."""
    today = _day(today)
    out = []
    if records is None or records.empty:
        return [{'duration': d, 'season': None, 'season_date': None, 'best': None, 'best_date': None}
                for d in durations]
    recs = records.copy()
    recs['date'] = pd.to_datetime(recs['date'])
    recent = recs[recs['date'].dt.normalize() >= today - pd.Timedelta(days=season_days - 1)]
    for d in durations:
        row = {'duration': d, 'season': None, 'season_date': None, 'best': None, 'best_date': None}
        for key, df in (('best', recs), ('season', recent)):
            sel = df[df['duration'] == d]
            if len(sel):
                top = sel.loc[sel['watts'].idxmax()]
                row[key], row[key + '_date'] = float(top['watts']), _day(top['date'])
        out.append(row)
    return out


def last_ride(stats):
    """The newest ride as a dict (None without rides)."""
    if stats is None or stats.empty:
        return None
    r = stats.sort_values('date').iloc[-1]
    return {k: (None if pd.isna(v) else v) for k, v in r.items()}
