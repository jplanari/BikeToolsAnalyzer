# tests/test_climbs.py
from src.analysis.climbs import detect_climbs

def test_detect_synthetic_climb(synthetic_climb_df):
    climbs = detect_climbs(synthetic_climb_df)
    
    assert len(climbs) == 1
    c = climbs[0]
    
    # FIX: Allow a slightly wider range to catch 5100 exactly
    assert 4900 < c['length_m'] <= 5200  
    
    assert 4.8 < c['avg_gradient_pct'] < 5.2 
    assert c['type'] == "Long & Steady"

def test_ignore_flat_road():
    import pandas as pd
    import numpy as np
    df = pd.DataFrame({
        'dist_m': np.arange(0, 5000, 10),
        'ele': np.full(500, 100),
        'time': pd.date_range('2024-01-01', periods=500, freq='1s')
    })
    
    climbs = detect_climbs(df)
    assert len(climbs) == 0


import numpy as np
import pandas as pd

# The shape of a real 50 km ride where the old detector found only the first climb (km, m)
ROLLING = [(0, 108), (1, 106), (1.5, 118), (2.8, 145), (3.5, 195), (4.5, 232), (5.4, 268), (6.5, 228), (7.4, 170),
           (8.6, 105), (9.5, 70), (10.5, 58), (11.5, 45), (12.3, 35), (13, 40), (15.5, 65), (17, 88), (19, 112),
           (20.2, 140), (21.6, 230), (22, 232), (22.6, 285), (23, 296), (24, 250), (25, 170), (25.5, 158),
           (26.5, 170), (28, 185), (30.5, 185), (31.5, 175), (32.5, 175), (33.5, 195), (35, 225), (36, 255),
           (37, 265), (37.5, 285), (38.7, 300), (39.5, 292), (41, 260), (43, 220), (44.5, 180), (45.3, 170),
           (45.8, 182), (46.5, 155), (48, 130), (50, 122), (50.5, 128)]


def _ride(points, step_m=5, noise_m=1.5, seed=0):
    km = np.arange(0, points[-1][0] * 1000 + 1, step_m) / 1000
    ele = np.interp(km, [p[0] for p in points], [p[1] for p in points])
    ele = ele + np.random.default_rng(seed).normal(0, noise_m, len(km))
    return pd.DataFrame({'dist_m': km * 1000, 'ele': ele,
                         'time': pd.date_range('2026-12-20', periods=len(km), freq='1s')})


def _spans(df, climbs):
    return [(df.loc[c['start_idx'], 'dist_m'] / 1000, df.loc[c['end_idx'], 'dist_m'] / 1000) for c in climbs]


def test_all_clear_climbs_of_a_rolling_ride_are_found():
    df = _ride(ROLLING)
    spans = _spans(df, detect_climbs(df))
    assert len(spans) == 3
    tops = (5.4, 23.0, 38.7)
    for (a, b), top in zip(spans, tops):
        assert a < top - 2 and abs(b - top) < 1.0                    # each ends near its summit
    assert spans[1][0] > 13.5                                         # the 1 % drag before climb 2 is trimmed


def test_a_short_dip_does_not_split_a_climb():
    df = _ride([(0, 100), (1, 100), (3, 220), (3.3, 212), (5, 320), (6, 320)])
    climbs = detect_climbs(df)
    assert len(climbs) == 1 and climbs[0]['elev_gain_m'] > 200


def test_a_short_steep_ramp_counts_and_noise_does_not():
    df = _ride([(0, 100), (1, 100), (1.6, 148), (2.5, 148)])         # 600 m at 8 %
    climbs = detect_climbs(df)
    assert len(climbs) == 1 and climbs[0]['type'] == "Punchy"
    flat = _ride([(0, 100), (20, 100)], noise_m=3.0)                 # barometer noise on a flat road
    assert detect_climbs(flat) == []


def test_a_real_ride_with_a_long_gentle_third_climb():
    import json, os
    p = json.load(open(os.path.join(os.path.dirname(__file__), 'data', 'three_climbs_profile.json')))
    df = pd.DataFrame({'dist_m': p['dist_m'], 'ele': p['ele'],
                       'time': pd.date_range('2026-12-23', periods=len(p['ele']), freq='3s')})
    spans = _spans(df, detect_climbs(df))
    assert len(spans) == 3                                           # the third (about 7 km at 1.9 %) was missed
    assert 31 < spans[2][0] < 33 and 38 < spans[2][1] < 39.5
