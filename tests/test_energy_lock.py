import os

import pytest

from enerfl.energy import (
    AlreadyRecording,
    Domain,
    EnergyRecorder,
    MachineLock,
    PowerMeter,
    default_lock_path,
)

def ALIVE(_pid):
    return True


def DEAD(_pid):
    return False


class ConstantPower(PowerMeter):
    def __init__(self):
        super().__init__(Domain.GPU, "accel0", min_interval_s=0.0)

    def read(self):
        return 100.0


def test_acquire_writes_pid_and_release_removes_the_file(tmp_path):
    path = str(tmp_path / "e.lock")
    lock = MachineLock(path)
    lock.acquire()
    assert lock.held
    assert os.path.exists(path)
    assert open(path).read().strip() == str(os.getpid())
    lock.release()
    assert not lock.held
    assert not os.path.exists(path)


def test_a_second_live_holder_is_refused(tmp_path):
    path = str(tmp_path / "e.lock")
    MachineLock(path, is_alive=ALIVE).acquire()
    with pytest.raises(AlreadyRecording):
        MachineLock(path, is_alive=ALIVE).acquire()


def test_a_stale_lock_is_stolen(tmp_path):
    path = str(tmp_path / "e.lock")
    open(path, "w").write("424242")
    lock = MachineLock(path, is_alive=DEAD)
    lock.acquire()
    assert lock.held
    assert open(path).read().strip() == str(os.getpid())


def test_a_garbage_lock_file_is_stolen(tmp_path):
    path = str(tmp_path / "e.lock")
    open(path, "w").write("")
    lock = MachineLock(path, is_alive=ALIVE)
    lock.acquire()
    assert lock.held


def test_force_steals_a_live_lock(tmp_path):
    path = str(tmp_path / "e.lock")
    MachineLock(path, is_alive=ALIVE).acquire()
    lock = MachineLock(path, is_alive=ALIVE)
    lock.acquire(force=True)
    assert lock.held


def test_release_without_acquire_is_safe(tmp_path):
    lock = MachineLock(str(tmp_path / "e.lock"))
    lock.release()
    assert not lock.held


def test_context_manager_acquires_and_releases(tmp_path):
    path = str(tmp_path / "e.lock")
    with MachineLock(path) as lock:
        assert lock.held
        assert os.path.exists(path)
    assert not os.path.exists(path)


def test_default_lock_path_is_absolute():
    assert os.path.isabs(default_lock_path())


def test_recorder_takes_and_releases_the_lock(tmp_path):
    path = str(tmp_path / "e.lock")
    rec = EnergyRecorder(
        [ConstantPower()],
        str(tmp_path),
        host="node1",
        interval_s=10.0,
        lock=MachineLock(path, is_alive=ALIVE),
    )
    rec.start()
    assert os.path.exists(path)
    rec.stop()
    assert not os.path.exists(path)


def test_two_recorders_on_one_machine_conflict(tmp_path):
    path = str(tmp_path / "e.lock")
    rec1 = EnergyRecorder(
        [ConstantPower()],
        str(tmp_path),
        host="node1",
        interval_s=10.0,
        lock=MachineLock(path, is_alive=ALIVE),
    )
    rec2 = EnergyRecorder(
        [ConstantPower()],
        str(tmp_path),
        host="node1",
        interval_s=10.0,
        lock=MachineLock(path, is_alive=ALIVE),
    )
    rec1.start()
    try:
        with pytest.raises(AlreadyRecording):
            rec2.start()
    finally:
        rec1.stop()
