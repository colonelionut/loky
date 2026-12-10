import io
import os

import pytest

from loky import process_executor
from loky.process_executor import _runnable_procs_running, _select_sensor


@pytest.mark.skipif(
    not os.path.exists("/proc/stat"), reason="requires /proc/stat"
)
def test_procs_running_sensor_on_real_proc():
    runnable = _runnable_procs_running()
    assert isinstance(runnable, float)
    assert runnable >= 0.0


def test_procs_running_sensor_unavailable(monkeypatch):
    def fail_open(*args, **kwargs):
        raise FileNotFoundError("/proc/stat")

    monkeypatch.setattr(process_executor, "open", fail_open, raising=False)
    assert _runnable_procs_running() is None


def test_select_sensor_default(monkeypatch):
    monkeypatch.delenv("LOKY_LOAD_SENSOR", raising=False)
    sensor, ramp = _select_sensor()
    assert sensor is _runnable_procs_running
    assert ramp == 1.0


def test_select_sensor_from_env(monkeypatch):
    fake = (lambda: 0.0, 0.1)
    monkeypatch.setitem(process_executor._SENSORS, "fake", fake)
    monkeypatch.setenv("LOKY_LOAD_SENSOR", "fake")
    assert _select_sensor() is fake


def test_max_load_unknown_sensor(monkeypatch):
    monkeypatch.setenv("LOKY_LOAD_SENSOR", "xyz")
    with pytest.raises(ValueError, match="LOKY_LOAD_SENSOR.*procs_running"):
        _select_sensor()


@pytest.mark.parametrize("value, expected", [(5, 4.0), (1, 0.0)])
def test_procs_running_sensor_parsing(monkeypatch, value, expected):
    content = f"cpu 1 2 3 4\nprocs_running {value}\nprocs_blocked 0\n"
    monkeypatch.setattr(
        process_executor,
        "open",
        lambda *a, **k: io.StringIO(content),
        raising=False,
    )
    assert _runnable_procs_running() == expected
