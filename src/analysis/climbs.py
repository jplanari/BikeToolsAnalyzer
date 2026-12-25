# src/climbs.py
from src.i18n import mark
import numpy as np
import pandas as pd


GRID_M = 10.0                 # elevation is resampled to this distance step
SMOOTH_M = 150.0              # and smoothed over this distance: GPS / barometer noise is a few metres
REVERSAL_M = 8.0              # a change of direction smaller than this is noise (hysteresis of the zigzag)
MIN_GAIN_M = 25.0
LONG_DRAG_GRADIENT = 1.5        # a long steady drag counts below min_gradient ...
LONG_DRAG_GAIN_M = 75.0         # ... when it gains at least this much
MIN_SCORE = 3000.0            # length (m) x average gradient (%): 1 km at 3 %, 500 m at 6 %, 6 km at 0.5 %
TRIM_WINDOW_M = 100.0         # flat approaches and false flats at the top are cut off ...
TRIM_GRADIENT = 1.5           # ... while the next 100 m rise less than this (%) or half the climb's average


def _profile(df):
    """Distance grid (m), smoothed elevation on it, and the row position of every grid point."""
    d = pd.to_numeric(df['dist_m'], errors='coerce').ffill().fillna(0).cummax().to_numpy(dtype=float)
    e = pd.to_numeric(df['ele'], errors='coerce').interpolate(limit_direction='both').to_numpy(dtype=float)
    grid = np.arange(d[0], d[-1] + GRID_M / 2, GRID_M)
    keep = np.r_[True, np.diff(d) > 0]                     # np.interp needs increasing distances
    eg = np.interp(grid, d[keep], e[keep])
    w = max(1, int(round(SMOOTH_M / GRID_M)))
    eg = pd.Series(eg).rolling(w, min_periods=1, center=True).median()
    eg = eg.rolling(w, min_periods=1, center=True).mean().to_numpy()
    rows = np.clip(np.searchsorted(d, grid, side='left'), 0, len(d) - 1)
    return grid, eg, rows


def _turning_points(e):
    """Alternating valleys and summits (grid positions), ignoring reversals smaller than REVERSAL_M."""
    pts, kind = [0], None                                  # kind: +1 rising towards a summit, -1 falling
    lo = hi = 0
    for i in range(1, len(e)):
        if kind != -1:                                     # rising or unknown: track the highest point
            if e[i] > e[hi]:
                hi = i
            if e[hi] - e[i] >= REVERSAL_M:
                pts.append(hi)
                kind, lo = -1, i
                continue
        if kind != 1:                                      # falling or unknown: track the lowest point
            if e[i] < e[lo]:
                lo = i
            if e[i] - e[lo] >= REVERSAL_M:
                if lo != pts[-1]:
                    pts.append(lo)
                kind, hi = 1, i
    pts.append(hi if kind == 1 else lo)
    return sorted(set(pts))


def _ascents(e, grid, join_dist):
    """(valley, summit) grid positions; an ascent interrupted by a small dip is one climb."""
    pts = _turning_points(e)
    raw = [(a, b) for a, b in zip(pts, pts[1:]) if e[b] - e[a] >= REVERSAL_M]
    merged = []
    for a, b in raw:
        if merged:
            pa, pb = merged[-1]
            drop = e[pb] - e[a]                            # height lost in the dip between the two
            gain = e[pb] - e[pa] + e[b] - e[a]
            if (e[b] > e[pb] and grid[a] - grid[pb] <= join_dist
                    and drop <= max(REVERSAL_M * 1.5, 0.15 * gain)):
                merged[-1] = (pa, b)
                continue
        merged.append((a, b))
    return merged


def _trim(e, grid, a, b):
    """Cut the flat run-up and the false flat at the top off a climb: the ends are moved in while the next
    TRIM_WINDOW_M rise less than TRIM_GRADIENT or half the climb's average gradient, whichever is more."""
    def grad(i, j):
        return (e[j] - e[i]) / max(grid[j] - grid[i], 1.0) * 100.0
    step = max(1, int(TRIM_WINDOW_M / GRID_M))
    if b - a <= 2 * step:
        return a, b
    low = max(TRIM_GRADIENT, 0.5 * grad(a, b))
    while b - a > 2 * step and grad(a, a + step) < low:
        a += 1
    while b - a > 2 * step and grad(b - step, b) < low:
        b -= 1
    return a, b


def _category(length_m, grade):
    if length_m > 5000 and grade > 3.0:
        return mark("Long & Steady")
    if length_m > 3000 and grade > 4.0:
        return mark("Mid & Average")
    if length_m > 1000 and grade > 5.0:
        return mark("Short & Steep")
    if grade >= 6.0:
        return mark("Punchy")
    return mark("Generic Climb")


def detect_climbs(df, min_gradient=2.0, min_length=400, join_dist=1500):
    """
    Climbs of a ride, from the elevation profile in distance (not time, so stops don't matter):

    1. elevation resampled every 10 m and smoothed over 150 m;
    2. split into ascents between valleys and summits, ignoring wiggles under 8 m;
    3. an ascent interrupted by a short dip (within join_dist and losing at most 15 % of the height gained, or
       12 m) is one climb;
    4. the flat run-up and the false flat at the top are trimmed;
    5. kept when it gains 25 m or more, is at least min_length long, averages min_gradient or more (or 1.5 %
       when it gains 75 m or more: a long steady drag) and scores length x gradient >= 3000 (1 km at 3 %).

    Returns dicts with start_idx / end_idx (index labels of df), length_m, elev_gain_m, avg_gradient_pct,
    vam_mph (m/h) and type. Also adds df['ele_smooth'] (used by get_climb_segments).
    """
    if df.empty or 'ele' not in df.columns or 'dist_m' not in df.columns or df['ele'].notna().sum() < 2:
        return []
    df['ele_smooth'] = df['ele'].rolling(window=15, min_periods=1, center=True).mean()
    grid, e, rows = _profile(df)
    if len(grid) < 3:
        return []
    out = []
    for a, b in _ascents(e, grid, join_dist):
        a, b = _trim(e, grid, a, b)
        length = float(grid[b] - grid[a])
        gain = float(e[b] - e[a])
        if length <= 0:
            continue
        grade = gain / length * 100.0
        steep_enough = grade >= min_gradient or (grade >= LONG_DRAG_GRADIENT and gain >= LONG_DRAG_GAIN_M)
        if gain < MIN_GAIN_M or length < min_length or not steep_enough or length * grade < MIN_SCORE:
            continue
        r0, r1 = int(rows[a]), int(rows[b])
        vam = 0.0
        if 'time' in df.columns:
            secs = (pd.Timestamp(df['time'].iloc[r1]) - pd.Timestamp(df['time'].iloc[r0])).total_seconds()
            vam = gain / (secs / 3600.0) if secs > 0 else 0.0
        out.append({'start_idx': df.index[r0], 'end_idx': df.index[r1], 'length_m': length,
                    'elev_gain_m': gain, 'avg_gradient_pct': grade, 'vam_mph': vam,
                    'type': _category(length, grade)})
    return out


def get_climb_segments(df, start_idx, end_idx):
    """
    Splits a specific climb into segments for detailed analysis.
    """
    climb_df = df.iloc[start_idx:end_idx]
    if climb_df.empty: return []

    start_dist = climb_df['dist_m'].iloc[0]
    total_length = climb_df['dist_m'].iloc[-1] - start_dist
    
    step_size = 2000
    if total_length < 10000: step_size = 1000
    if total_length < 2000: step_size = 500 
    if total_length < 1000: step_size = 250 
    
    segments = []
    curr = start_dist
    
    while curr < climb_df['dist_m'].iloc[-1]:
        next_mark = curr + step_size
        mask = (climb_df['dist_m'] >= curr) & (climb_df['dist_m'] < next_mark)
        sub = climb_df.loc[mask]
        
        if not sub.empty:
            s_ele = sub['ele_smooth'].iloc[0]
            e_ele = sub['ele_smooth'].iloc[-1]
            dist = sub['dist_m'].iloc[-1] - sub['dist_m'].iloc[0]
            grad = ((e_ele - s_ele) / dist) * 100 if dist > 0 else 0
            
            segments.append({
                'start_dist': sub['dist_m'].iloc[0],
                'end_dist': sub['dist_m'].iloc[-1],
                'start_ele': s_ele,
                'end_ele': e_ele,
                'avg_grad': grad,
                'segment_idx_start': sub.index[0],
                'segment_idx_end': sub.index[-1]
            })
        curr = next_mark
        
    return segments
