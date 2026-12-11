import os
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path


class AlreadyRecording(RuntimeError):
    pass


def default_lock_path() -> str:
    return str(Path(tempfile.gettempdir()) / "enerfl-energy.lock")


def _win_pid_alive(pid: int) -> bool:
    import ctypes

    PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
    STILL_ACTIVE = 259
    kernel32 = ctypes.windll.kernel32
    handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
    if not handle:
        return False
    try:
        code = ctypes.c_ulong()
        if kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
            return code.value == STILL_ACTIVE
        return True
    finally:
        kernel32.CloseHandle(handle)


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if sys.platform == "win32":
        return _win_pid_alive(pid)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return True
    return True


class MachineLock:
    def __init__(
        self,
        path: str | None = None,
        *,
        is_alive: Callable[[int], bool] = _pid_alive,
    ) -> None:
        self._path = path or default_lock_path()
        self._is_alive = is_alive
        self._acquired = False

    @property
    def path(self) -> str:
        return self._path

    @property
    def held(self) -> bool:
        return self._acquired

    def _read_pid(self) -> int:
        try:
            text = Path(self._path).read_text().strip()
        except (FileNotFoundError, OSError):
            return -1
        try:
            return int(text)
        except ValueError:
            return -1

    def _is_stale(self) -> bool:
        pid = self._read_pid()
        return pid <= 0 or not self._is_alive(pid)

    def _remove_quietly(self) -> None:
        try:
            os.remove(self._path)
        except FileNotFoundError:
            pass

    def acquire(self, *, force: bool = False) -> "MachineLock":
        if force:
            self._remove_quietly()
        for _ in range(2):
            try:
                fd = os.open(
                    self._path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644
                )
            except FileExistsError:
                if not self._is_stale():
                    raise AlreadyRecording(
                        f"another recorder holds {self._path} "
                        f"(pid {self._read_pid()})"
                    )
                self._remove_quietly()
                continue
            try:
                os.write(fd, str(os.getpid()).encode())
            finally:
                os.close(fd)
            self._acquired = True
            return self
        raise AlreadyRecording(f"could not acquire {self._path}")

    def release(self) -> None:
        if self._acquired:
            self._remove_quietly()
            self._acquired = False

    def __enter__(self) -> "MachineLock":
        return self.acquire()

    def __exit__(self, *_exc: object) -> None:
        self.release()
