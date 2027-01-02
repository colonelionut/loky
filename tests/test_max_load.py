import ctypes
import io
import os
import subprocess
import sys
import threading
import time
import warnings

import pytest

from loky import process_executor
from loky import ProcessPoolExecutor, get_reusable_executor
from loky.process_executor import (
    _own_running_threads,
    _resolve_max_load,
    _invert_loadavg,
    _InvertedLoadavg,
    _runnable_loadavg,
    _runnable_procs_running,
    _runnable_procs_running_max,
    _select_sensor,
)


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
    assert sensor is _runnable_procs_running_max
    assert ramp == 1.0


def test_select_sensor_from_env(monkeypatch):
    fake = (lambda: 0.0, 0.1)
    monkeypatch.setitem(process_executor._SENSORS, "fake", fake)
    monkeypatch.setenv("LOKY_LOAD_SENSOR", "fake")
    assert _select_sensor() == fake


def test_max_load_unknown_sensor(monkeypatch):
    monkeypatch.setenv("LOKY_LOAD_SENSOR", "xyz")
    with pytest.raises(ValueError, match="LOKY_LOAD_SENSOR.*procs_running"):
        _select_sensor()


@pytest.mark.parametrize("value, expected", [(5, 4.0), (1, 0.0)])
def test_procs_running_sensor_parsing(monkeypatch, value, expected):
    content = f"cpu 1 2 3 4\nprocs_running {value}\nprocs_blocked 0\n"
    monkeypatch.setattr(
        process_executor, "_own_running_threads", lambda: {"1"}
    )
    monkeypatch.setattr(
        process_executor,
        "open",
        lambda *a, **k: io.StringIO(content),
        raising=False,
    )
    assert _runnable_procs_running() == expected


@pytest.mark.parametrize(
    "before, after",
    [({"1"}, {"1", "2"}), ({"1", "2"}, {"1"}), ({"1", "2"}, {"1", "3"})],
)
def test_procs_running_sensor_thread_state_changes(monkeypatch, before, after):
    # Thread 1 reads the sensor, the others run only before or after that.
    threads = iter([before, after])
    monkeypatch.setattr(
        process_executor, "_own_running_threads", lambda: next(threads)
    )
    monkeypatch.setattr(
        process_executor,
        "open",
        lambda *a, **k: io.StringIO("procs_running 7\n"),
        raising=False,
    )
    assert _runnable_procs_running() == 6.0


@pytest.mark.skipif(
    not os.path.exists("/proc/self/task"), reason="requires /proc/self/task"
)
def test_own_running_threads_real_proc():
    # At least the thread running this test is runnable.
    assert len(_own_running_threads()) >= 1


@pytest.mark.skipif(
    not os.path.exists("/proc/self/task"), reason="requires /proc/self/task"
)
@pytest.mark.parametrize(
    "stat, at_least_one",
    [
        ("1234 (my (odd) thread) R 1 2 3", True),
        ("1234 (a) R) S 1 2 3", False),
    ],
)
def test_own_running_threads_parsing(monkeypatch, stat, at_least_one):
    # Every thread gets the same fake stat line. The name can contain
    # spaces and parentheses, so the state is the field after the last ")".
    monkeypatch.setattr(
        process_executor,
        "open",
        lambda *a, **k: io.StringIO(stat),
        raising=False,
    )
    n_running = len(_own_running_threads())
    if at_least_one:
        assert n_running >= 1
    else:
        assert n_running == 0


def test_procs_running_max_takes_highest_reading(monkeypatch):
    readings = iter([3.0, 5.0, 4.0, 2.0, 1.0])
    monkeypatch.setattr(
        process_executor, "_runnable_procs_running", lambda: next(readings)
    )
    monkeypatch.setattr(process_executor, "_PROCS_RUNNING_SAMPLE_GAP", 0)
    assert _runnable_procs_running_max() == 5.0


def test_procs_running_max_unavailable(monkeypatch):
    monkeypatch.setattr(
        process_executor, "_runnable_procs_running", lambda: None
    )
    assert _runnable_procs_running_max() is None


def test_loadavg_sensor(monkeypatch):
    monkeypatch.setattr(
        os, "getloadavg", lambda: (1.5, 1.0, 0.5), raising=False
    )
    assert _runnable_loadavg() == 1.5


def test_loadavg_sensor_unavailable(monkeypatch):
    monkeypatch.delattr(os, "getloadavg", raising=False)
    assert _runnable_loadavg() is None


def _kernel_loadavg(load, n_runnable):
    # calc_load() from include/linux/sched/loadavg.h, on fixed-point values.
    active = n_runnable * 2048
    new = load * 1884 + active * (2048 - 1884)
    if active >= load:
        new += 2047
    return new // 2048


@pytest.mark.parametrize("n_runnable", [0, 1, 6, 16, 32])
@pytest.mark.parametrize("updates", [1, 2, 3])
def test_invert_loadavg_on_kernel_filter(n_runnable, updates):
    # /proc/loadavg shows 2 decimals: the rounding error of up to 0.005 on
    # each reading, amplified by the inversion, stays below 0.15.
    load = 4 * 2048
    old = round(load / 2048, 2)
    for _ in range(updates):
        load = _kernel_loadavg(load, n_runnable)
    new = round(load / 2048, 2)
    assert _invert_loadavg(old, new, updates) == pytest.approx(
        n_runnable, abs=0.15
    )


def test_select_sensor_with_state(monkeypatch):
    class Sensor:
        def __call__(self):
            return 0.0

    monkeypatch.setitem(process_executor._SENSORS, "fake", (Sensor, 0.1))
    monkeypatch.setenv("LOKY_LOAD_SENSOR", "fake")
    first, _ = _select_sensor()
    second, _ = _select_sensor()
    assert isinstance(first, Sensor)
    assert first is not second


@pytest.fixture
def fake_loadavg(monkeypatch):
    state = {"now": 100.0, "load": 6.0}
    monkeypatch.setattr(process_executor, "monotonic", lambda: state["now"])
    monkeypatch.setattr(
        process_executor, "_runnable_loadavg", lambda: state["load"]
    )
    return state


def _next_loadavg(load, n_runnable):
    a = process_executor._LOADAVG_DECAY
    return a * load + (1 - a) * n_runnable


def test_loadavg_inverted_follows_changes(fake_loadavg):
    sensor = _InvertedLoadavg()
    assert sensor() == 6.0
    for n_runnable in (10, 3, 0, 16):
        fake_loadavg["now"] += 5
        fake_loadavg["load"] = _next_loadavg(fake_loadavg["load"], n_runnable)
        assert sensor() == pytest.approx(n_runnable)


def test_loadavg_inverted_after_constant_load(fake_loadavg):
    # The load stays at 6 for a minute, then 10 tasks run for one update: the
    # minute without any change must not be counted in the inversion.
    sensor = _InvertedLoadavg()
    for _ in range(13):
        assert sensor() == pytest.approx(6.0)
        fake_loadavg["now"] += 5
    fake_loadavg["load"] = _next_loadavg(6.0, 10)
    assert sensor() == pytest.approx(10)


def test_loadavg_inverted_between_updates(fake_loadavg):
    sensor = _InvertedLoadavg()
    sensor()
    fake_loadavg["now"] += 5
    fake_loadavg["load"] = _next_loadavg(6.0, 10)
    assert sensor() == pytest.approx(10)
    fake_loadavg["now"] += 1
    assert sensor() == pytest.approx(10)


def test_loadavg_inverted_unavailable(fake_loadavg):
    fake_loadavg["load"] = None
    assert _InvertedLoadavg()() is None


@pytest.mark.skipif(
    not os.path.exists("/proc/self/task"), reason="requires /proc/self/task"
)
def test_own_running_threads_non_utf8_name():
    # prctl(PR_SET_NAME) accepts any bytes, here a truncated UTF-8 name.
    def set_name_and_wait():
        ctypes.CDLL(None).prctl(15, b"worker-\xc8", 0, 0, 0)
        ready.set()
        done.wait()

    ready, done = threading.Event(), threading.Event()
    thread = threading.Thread(target=set_name_and_wait)
    thread.start()
    try:
        assert ready.wait(10)
        assert len(_own_running_threads()) >= 1
    finally:
        done.set()
        thread.join()


@pytest.mark.skipif(
    not os.path.exists("/proc/stat"), reason="requires /proc/stat"
)
def test_procs_running_sensor_sets_encoding():
    # PEP 597: no EncodingWarning when it is turned into an error.
    code = (
        "from loky.process_executor import _runnable_procs_running;"
        "assert _runnable_procs_running() is not None"
    )
    options = ["-X", "warn_default_encoding", "-W", "error::EncodingWarning"]
    subprocess.run([sys.executable, *options, "-c", code], check=True)


def test_resolve_max_load_none_without_env(monkeypatch):
    monkeypatch.delenv("LOKY_MAX_LOAD", raising=False)
    assert _resolve_max_load(None) is None


def test_resolve_max_load_explicit(monkeypatch):
    monkeypatch.delenv("LOKY_MAX_LOAD", raising=False)
    assert _resolve_max_load(1.5) == 1.5


def test_resolve_max_load_from_env(monkeypatch):
    monkeypatch.setenv("LOKY_MAX_LOAD", "2")
    assert _resolve_max_load(None) == 2.0


def test_max_load_env_priority(monkeypatch):
    monkeypatch.setenv("LOKY_MAX_LOAD", "3")
    assert _resolve_max_load(1.0) == 1.0


@pytest.mark.parametrize("value", [0, -1, float("nan")])
def test_max_load_invalid_argument(monkeypatch, value):
    monkeypatch.delenv("LOKY_MAX_LOAD", raising=False)
    with pytest.raises(ValueError, match="max_load must be greater than 0"):
        _resolve_max_load(value)


def test_max_load_invalid_env_not_a_number(monkeypatch):
    monkeypatch.setenv("LOKY_MAX_LOAD", "abc")
    with pytest.raises(ValueError, match="LOKY_MAX_LOAD.*'abc'"):
        _resolve_max_load(None)


@pytest.mark.parametrize("value", ["0", "-1", "nan"])
def test_max_load_invalid_env(monkeypatch, value):
    monkeypatch.setenv("LOKY_MAX_LOAD", value)
    with pytest.raises(ValueError, match="max_load must be greater than 0"):
        _resolve_max_load(None)


def test_executor_without_max_load(monkeypatch):
    monkeypatch.delenv("LOKY_MAX_LOAD", raising=False)
    executor = ProcessPoolExecutor(max_workers=2)
    try:
        assert executor._max_load is None
        assert executor._load_sensor is None
    finally:
        executor.shutdown(wait=True)


def test_executor_with_max_load(monkeypatch):
    monkeypatch.delenv("LOKY_LOAD_SENSOR", raising=False)
    executor = ProcessPoolExecutor(max_workers=2, max_load=1.0)
    try:
        assert executor._max_load == 1.0
        assert (
            executor._load_sensor
            == process_executor._SENSORS["procs_running_max"]
        )
    finally:
        executor.shutdown(wait=True)


def test_max_load_reusable_kwargs(monkeypatch):
    monkeypatch.delenv("LOKY_MAX_LOAD", raising=False)
    monkeypatch.delenv("LOKY_LOAD_SENSOR", raising=False)
    e1 = get_reusable_executor(max_workers=2)
    e2 = get_reusable_executor(max_workers=2, max_load=1.0)
    try:
        assert e1 is not e2
        assert e1._max_load is None
        assert e2._max_load == 1.0
    finally:
        e2.shutdown(wait=True)


def test_spawn_worker_records_last_spawn():
    executor = ProcessPoolExecutor(max_workers=2)
    try:
        assert executor._last_spawn == 0.0
        assert executor.submit(abs, -1).result() == 1
        assert executor._last_spawn > 0
    finally:
        executor.shutdown(wait=True)


def _square_slowly(x):
    time.sleep(0.01)
    return x * x


def _submit_for(executor, duration, interval=0.02):
    # Without the manager thread retry, the pool only grows on submit, so
    # keep submitting for several ramp intervals.
    futures = []
    deadline = time.monotonic() + duration
    while time.monotonic() < deadline:
        i = len(futures)
        futures.append((i, executor.submit(_square_slowly, i)))
        time.sleep(interval)
    return futures


def _check_results(futures):
    for i, future in futures:
        assert future.result(timeout=30) == i * i


@pytest.fixture
def fake_load(monkeypatch):
    load = {"runnable": 0.0}
    monkeypatch.setitem(
        process_executor._SENSORS, "fake", (lambda: load["runnable"], 0.1)
    )
    monkeypatch.setenv("LOKY_LOAD_SENSOR", "fake")
    monkeypatch.delenv("LOKY_MAX_LOAD", raising=False)
    return load


def test_max_load_none_unchanged(monkeypatch):
    monkeypatch.delenv("LOKY_MAX_LOAD", raising=False)
    executor = ProcessPoolExecutor(max_workers=4)
    try:
        future = executor.submit(_square_slowly, 3)
        assert len(executor._processes) == 4
        assert future.result() == 9
    finally:
        executor.shutdown(wait=True)


def test_max_load_full_machine(fake_load):
    fake_load["runnable"] = 1000
    executor = ProcessPoolExecutor(max_workers=4, max_load=1.0)
    try:
        futures = _submit_for(executor, 1.0)
        assert len(executor._processes) == 1
        _check_results(futures)
        assert len(executor._processes) == 1
    finally:
        executor.shutdown(wait=True)


def test_max_load_empty_machine_fills_the_pool(fake_load):
    executor = ProcessPoolExecutor(max_workers=4, max_load=1.0)
    try:
        futures = _submit_for(executor, 1.5)
        _check_results(futures)
        assert len(executor._processes) == 4
    finally:
        executor.shutdown(wait=True)


class _FakePool:
    """Executors that share a fake machine and do not start any process."""

    def __init__(self, monkeypatch, cpus, foreign=0, n_executors=1):
        self.foreign = foreign
        self.now = 1000.0
        monkeypatch.delenv("LOKY_MAX_LOAD", raising=False)
        monkeypatch.setenv("LOKY_LOAD_SENSOR", "fake")
        monkeypatch.setitem(
            process_executor._SENSORS, "fake", (lambda: self.runnable, 1.0)
        )
        monkeypatch.setattr(process_executor.os, "cpu_count", lambda: cpus)
        monkeypatch.setattr(process_executor, "monotonic", lambda: self.now)
        self.sizes = [0] * n_executors
        self.executors = []
        for i in range(n_executors):
            executor = ProcessPoolExecutor(max_workers=cpus, max_load=1.0)
            executor._processes = range(0)
            executor._spawn_worker = lambda i=i: self._spawn(i)
            self.executors.append(executor)

    def _spawn(self, i):
        self.sizes[i] += 1
        self.executors[i]._processes = range(self.sizes[i])
        self.executors[i]._last_spawn = self.now

    def step(self):
        # All the executors read the sensor before any new worker runs.
        self.runnable = self.foreign + sum(self.sizes)
        for executor in self.executors:
            executor._adjust_process_count_by_load()
        self.now += 1.0
        return list(self.sizes)


@pytest.mark.parametrize(
    "cpus, foreign, expected",
    [
        (16, 0, [8, 12, 14, 15, 16, 16]),
        (16, 3, [7, 10, 12, 13, 13, 13]),
        (6, 3, [2, 3, 3, 3, 3, 3]),
        (16, 16, [1, 1, 1, 1, 1, 1]),
    ],
)
def test_max_load_takes_half_of_free_cpus(
    monkeypatch, cpus, foreign, expected
):
    pool = _FakePool(monkeypatch, cpus, foreign)
    assert [pool.step()[0] for _ in expected] == expected


def test_max_load_two_executors_share_the_machine(monkeypatch):
    # Both see the same free CPUs at each step. Rounding can add one worker.
    pool = _FakePool(monkeypatch, 16, n_executors=2)
    for _ in range(8):
        sizes = pool.step()
    assert sizes[0] == sizes[1]
    assert 16 <= sum(sizes) <= 17


@pytest.mark.skipif(
    (os.cpu_count() or 1) < 4, reason="requires at least 4 CPUs"
)
def test_max_load_stops_at_threshold(monkeypatch):
    # Other processes use all the CPUs but 2. Like the real sensor, the fake
    # one also counts the workers of the executor.
    holder = {}

    def sensor():
        return len(holder["executor"]._processes) + os.cpu_count() - 2

    monkeypatch.setitem(process_executor._SENSORS, "fake", (sensor, 0.1))
    monkeypatch.setenv("LOKY_LOAD_SENSOR", "fake")
    executor = ProcessPoolExecutor(max_workers=4, max_load=1)
    holder["executor"] = executor
    try:
        futures = _submit_for(executor, 1.5)
        _check_results(futures)
        assert len(executor._processes) == 2
    finally:
        executor.shutdown(wait=True)


def test_max_load_sensor_none(fake_load):
    fake_load["runnable"] = None
    executor = ProcessPoolExecutor(max_workers=4, max_load=1.0)
    try:
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            futures = _submit_for(executor, 0.5)
        _check_results(futures)
        assert len(executor._processes) == 4
        messages = [str(w.message) for w in record]
        assert sum("no load sensor" in m for m in messages) == 1, messages
    finally:
        executor.shutdown(wait=True)


def test_max_load_sensor_read_once_per_interval(monkeypatch):
    # On a full machine no worker is started, but the sensor must still be
    # read at most once per ramp interval, whatever the number of submits.
    readings = []

    def sensor():
        readings.append(time.monotonic())
        return 1000

    monkeypatch.setitem(process_executor._SENSORS, "fake", (sensor, 0.1))
    monkeypatch.setenv("LOKY_LOAD_SENSOR", "fake")
    executor = ProcessPoolExecutor(max_workers=4, max_load=1.0)
    try:
        futures = _submit_for(executor, 1.0, interval=0.005)
        _check_results(futures)
        assert len(futures) > 2 * len(readings)
        assert len(readings) >= 2
        gaps = [b - a for a, b in zip(readings, readings[1:])]
        assert all(gap >= 0.099 for gap in gaps), gaps
    finally:
        executor.shutdown(wait=True)


def test_adjust_logged_only_when_pool_changes(fake_load, monkeypatch):
    fake_load["runnable"] = 1000
    messages = []
    monkeypatch.setattr(
        process_executor.mp.util, "debug", lambda m, *a: messages.append(m)
    )
    executor = ProcessPoolExecutor(max_workers=4, max_load=1.0)
    try:
        _check_results(_submit_for(executor, 0.3))
        adjusted = [m for m in messages if "Adjusted process count" in m]
        assert len(adjusted) == 1, adjusted
    finally:
        executor.shutdown(wait=True)


def test_max_load_decisions_are_logged(fake_load, monkeypatch):
    fake_load["runnable"] = 1000
    messages = []
    monkeypatch.setattr(
        process_executor.mp.util, "debug", lambda m, *a: messages.append(m)
    )
    executor = ProcessPoolExecutor(max_workers=4, max_load=1.0)
    try:
        _check_results(_submit_for(executor, 0.3))
        decisions = [m for m in messages if "max_load decision" in m]
        assert decisions
        assert all("runnable=1000.00" in m for m in decisions)
        assert "workers=0 new=1" in decisions[0]
        assert all("workers=1 new=0" in m for m in decisions[1:])
    finally:
        executor.shutdown(wait=True)


def test_max_load_grows_without_submit(fake_load):
    fake_load["runnable"] = 1000
    executor = ProcessPoolExecutor(max_workers=4, max_load=1.0)
    try:
        futures = [executor.submit(time.sleep, 1.0) for _ in range(12)]
        time.sleep(0.5)
        assert len(executor._processes) == 1
        fake_load["runnable"] = 0
        deadline = time.monotonic() + 10
        while len(executor._processes) < 4 and time.monotonic() < deadline:
            time.sleep(0.01)
        assert len(executor._processes) == 4
        for future in futures:
            future.result(timeout=30)
    finally:
        executor.shutdown(wait=True)


def test_max_load_sensor_not_read_when_idle(monkeypatch):
    readings = []

    def sensor():
        readings.append(time.monotonic())
        return 1000

    monkeypatch.setitem(process_executor._SENSORS, "fake", (sensor, 0.05))
    monkeypatch.setenv("LOKY_LOAD_SENSOR", "fake")
    executor = ProcessPoolExecutor(max_workers=4, max_load=1.0)
    try:
        for future in [executor.submit(time.sleep, 0.1) for _ in range(4)]:
            future.result()
        n_readings = len(readings)
        assert n_readings > 1
        time.sleep(0.5)
        assert len(readings) == n_readings
    finally:
        executor.shutdown(wait=True)


@pytest.mark.parametrize("wait", [True, False])
def test_max_load_shutdown_with_pending_tasks(fake_load, wait):
    # The manager thread must not start workers on a closed executor.
    executor = ProcessPoolExecutor(max_workers=4, max_load=1.0)
    fake_load["runnable"] = 1000
    futures = [executor.submit(_square_slowly, i) for i in range(50)]
    fake_load["runnable"] = 0
    executor.shutdown(wait=wait)
    _check_results(enumerate(futures))
