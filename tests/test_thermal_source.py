"""Which air temperature the heat model uses: the head unit's sensor, the weather service, or neither."""
import numpy as np
import pandas as pd
import pytest

pytest.importorskip("streamlit_folium")              # the ride page needs it; CI has it
from src.viz import ride_analysis as ra  # noqa: E402


@pytest.fixture
def pick(monkeypatch):
    choice = {}
    monkeypatch.setattr(ra, "remembered", lambda widget, key, default, *a, **k: choice.get('value', default))
    monkeypatch.setattr(ra.st, "caption", lambda *a, **k: None)
    return choice


def test_device_and_weather_both_available_lets_the_rider_choose(pick):
    df = pd.DataFrame({'temp_c': [23.0, 10.0, 6.0], 'weather_temp_c': [5.0, 5.5, 6.0]})
    out, src = ra._thermal_air_temperature(df)
    assert src == 'device' and list(out['temp_c']) == [23.0, 10.0, 6.0]
    pick['value'] = 'weather'
    out, src = ra._thermal_air_temperature(df)
    assert src == 'weather' and list(out['temp_c']) == [5.0, 5.5, 6.0]


def test_without_a_sensor_the_weather_copy_is_not_called_the_device(pick):
    df = pd.DataFrame({'temp_c': [5.0, 5.5], 'weather_temp_c': [5.0, 5.5]})
    assert ra._thermal_air_temperature(df)[1] == 'weather'


def test_no_temperature_at_all_falls_back_to_the_default(pick):
    out, src = ra._thermal_air_temperature(pd.DataFrame({'power': [200.0]}))
    assert src == 'default'
    out, src = ra._thermal_air_temperature(pd.DataFrame({'temp_c': [np.nan, np.nan]}))
    assert src == 'default' and 'temp_c' not in out.columns
