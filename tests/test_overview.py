"""Dashboard numbers (src/analysis/overview.py) and the goal stored with the rider."""
import pandas as pd
import pytest

from src.analysis import overview as ov
from src.data import db

TODAY = pd.Timestamp("2026-12-30")          # a Wednesday


def _stats(rows):
    """rows: (date, hours, km, tss)."""
    return pd.DataFrame([{'ride_id': i, 'date': pd.Timestamp(d), 'moving_s': h * 3600, 'duration_s': h * 3600 + 600,
                          'distance_km': km, 'elevation_m': km * 10, 'tss': tss, 'kj': None}
                         for i, (d, h, km, tss) in enumerate(rows)])


def test_week_start_is_monday():
    assert ov.week_start(TODAY) == pd.Timestamp("2026-12-28")
    assert ov.week_start("2026-12-28 18:00") == pd.Timestamp("2026-12-28")


def test_this_week_compares_with_the_same_days_of_last_week():
    s = _stats([("2026-12-28 08:00", 2, 60, 100), ("2026-12-30 08:00", 1, 30, 50),     # this week
                ("2026-12-22 08:00", 1.5, 40, 80),                                      # last Tuesday
                ("2026-12-26 08:00", 4, 120, 200)])                                     # last Saturday
    w = ov.this_week(s, TODAY)
    assert w['now']['rides'] == 2 and w['now']['hours'] == pytest.approx(3) and w['now']['km'] == 90
    assert w['same_days_last_week']['hours'] == pytest.approx(1.5)
    assert w['last_week']['hours'] == pytest.approx(5.5)


def test_hours_fall_back_to_elapsed_time():
    s = _stats([("2026-12-29", 1, 30, 50)])
    s.loc[0, 'moving_s'] = None
    assert ov.totals(s)['hours'] == pytest.approx(1 + 600 / 3600)


def test_weekly_includes_empty_weeks():
    s = _stats([("2026-12-29", 2, 60, 100), ("2026-12-08", 1, 30, 40)])
    wk = ov.weekly(s, TODAY, weeks=4)
    assert list(wk['week']) == list(pd.date_range("2026-12-07", "2026-12-28", freq="7D"))
    assert list(wk['hours']) == [1, 0, 0, 2]


def test_year_streaks_biggest_week_and_last_year():
    s = _stats([("2026-12-27", 1, 30, 50), ("2026-12-28", 1, 30, 50), ("2026-12-29", 1, 30, 50),
                ("2026-12-30", 3, 100, 150), ("2026-03-01", 5, 150, 200), ("2026-03-02", 1, 20, 20),
                ("2025-06-01", 2, 50, 80), ("2025-12-31", 2, 50, 80)])
    y = ov.year(s, TODAY)
    assert y['rides'] == 6 and y['km'] == 360 and y['active_days'] == 6
    assert y['streak'] == 4 and y['streak_from'] == pd.Timestamp("2026-12-27")
    assert y['streak_now'] == 4
    assert y['big_week']['hours'] == pytest.approx(5)
    assert y['longest']['km'] == 150
    assert y['last_year_km'] == 50                    # 31 Dec 2025 is after 30 Dec of last year


def test_current_streak_survives_a_rest_day_today():
    days = [pd.Timestamp("2026-12-28"), pd.Timestamp("2026-12-29")]
    assert ov.current_streak(days, TODAY) == 2
    assert ov.current_streak(days, TODAY + pd.Timedelta(days=1)) == 0


def test_daily_minutes_fill_rest_days():
    s = _stats([("2026-12-28 07:00", 1, 30, 50), ("2026-12-28 18:00", 0.5, 15, 20)])
    m = ov.daily_minutes(s, "2026-12-27", TODAY)
    assert list(m) == [0, 90, 0, 0]


@pytest.mark.parametrize("days,phase", [(200, "Base"), (78, "Base"), (77, "Build"), (36, "Build"),
                                        (35, "Sharpen"), (15, "Sharpen"), (14, "Taper"), (0, "Taper")])
def test_goal_phase_counts_back_from_the_event(days, phase):
    g = ov.goal_countdown(TODAY + pd.Timedelta(days=days), TODAY)
    assert g['days'] == days and g['phase'] == phase


def test_goal_in_the_past_or_missing_gives_nothing():
    assert ov.goal_countdown(None, TODAY) is None
    assert ov.goal_countdown("2026-12-01", TODAY) is None
    assert ov.goal_countdown("not a date", TODAY) is None


def test_power_bests_season_and_all_time():
    recs = pd.DataFrame([{'duration': 300, 'watts': 400, 'date': pd.Timestamp("2026-06-01"), 'ride_id': 1},
                         {'duration': 300, 'watts': 360, 'date': pd.Timestamp("2026-12-01"), 'ride_id': 2},
                         {'duration': 60, 'watts': 500, 'date': pd.Timestamp("2026-12-20"), 'ride_id': 3}])
    b = {r['duration']: r for r in ov.power_bests(recs, TODAY)}
    assert b[300]['best'] == 400 and b[300]['season'] == 360 and b[300]['season_date'] == pd.Timestamp("2026-12-01")
    assert b[60]['season'] == b[60]['best'] == 500
    assert b[5]['best'] is None
    assert all(r['best'] is None for r in ov.power_bests(pd.DataFrame(), TODAY))


def test_last_ride_is_the_newest():
    s = _stats([("2026-12-29", 1, 30, 50), ("2026-12-30", 2, 60, 90), ("2026-12-01", 3, 90, 120)])
    assert ov.last_ride(s)['tss'] == 90
    assert ov.last_ride(pd.DataFrame()) is None


@pytest.fixture
def temp_db(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_FILE", str(tmp_path / "test.db"))
    db.init_db()
    db.save_user("Rider", 250, 170, 70.0, 180.0)


def test_goal_is_stored_trimmed_and_cleared(temp_db):
    assert db.set_user_goal("Rider", "  3 Nacions  ", pd.Timestamp("2027-06-05").date())
    u = db.get_user_data("Rider")
    assert u['goal_name'] == "3 Nacions" and u['goal_date'] == "2027-06-05"
    assert db.set_user_goal("Rider", "x" * 200, "2027-06-05")
    assert len(db.get_user_data("Rider")['goal_name']) == db.users.GOAL_NAME_MAX
    assert not db.set_user_goal("Rider", "Bad", "not a date")
    assert db.set_user_goal("Rider", "ignored", None)
    u = db.get_user_data("Rider")
    assert u['goal_name'] is None and u['goal_date'] is None
