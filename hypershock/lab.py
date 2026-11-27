"""Zero-internet offline research lab: execute candidate code, verify it, time it, score it.

Isolation model (be clear-eyed about it):
  * Each candidate runs in a fresh `python -I` subprocess, in a fresh temp dir,
    with a stripped environment and a hard wall-clock timeout.
  * A prelude installed *before* candidate code runs disables networking
    (socket constructors/DNS), blocks importing urllib/http/ssl/subprocess/
    multiprocessing/ctypes/asyncio, disables os.system/exec*/spawn*/fork,
    makes file writes fail, and (on Linux) caps address space.
  * Expected outputs, benchmark inputs and the timer/comparison functions are
    all captured *before* candidate code executes, so the candidate cannot
    patch them to fake a pass.
This is an in-process Python guard: it stops the model's code from reaching
the network or spawning processes by any normal route, and every attempt is
recorded as a security violation (reward 0). It is not a kernel-level
boundary; for hostile code, additionally run the lab inside a container or VM
with networking disabled (e.g. `docker run --network none`).
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING, Dict, List, Optional

if TYPE_CHECKING:
    from hypershock.curriculum import Task

# --------------------------------------------------------------------------- #
# The program that runs inside the sandbox subprocess.
# --------------------------------------------------------------------------- #
_RUNNER_SOURCE = r'''
import builtins, copy, io, json, math, os, sys, time, traceback

# Allowed libraries are imported *before* the gate closes.
import numpy as np
import array, bisect, collections, functools, heapq, itertools, operator, random, re, statistics
import socket as _socket_mod

payload_path, result_path = sys.argv[1], sys.argv[2]
with open(payload_path, "r", encoding="utf-8") as _f:
    payload = json.load(_f)
_result_fh = open(result_path, "w", encoding="utf-8")   # only writable handle we keep

_VIOLATIONS = []

class LabSecurityViolation(PermissionError):
    pass

def _deny(what):
    def _blocked(*args, **kwargs):
        _VIOLATIONS.append(what)
        raise LabSecurityViolation(what + " is disabled inside the Hypershock offline lab")
    return _blocked

# ---------------------------------------------------------------- trusted setup
# Run reference + build tests/bench inputs before any candidate code exists.
_ref_ns = {"__name__": "__reference__"}
exec(compile(payload["reference"], "<reference>", "exec"), _ref_ns)
_reference = _ref_ns[payload["entry_point"]]
_inputs_ns = {"__name__": "__inputs__"}
exec(compile(payload["inputs"], "<inputs>", "exec"), _inputs_ns)
_tests = _inputs_ns["make_tests"]()
_bench_args = _inputs_ns["make_bench"]()
_expected = [_reference(*copy.deepcopy(args)) for args in _tests]

_perf = time.perf_counter
_deepcopy = copy.deepcopy

def _sig_one(x):
    if isinstance(x, np.ndarray):
        return "ndarray%s %s" % (tuple(x.shape), x.dtype)
    if isinstance(x, (list, tuple)):
        return "%s[len=%d]" % (type(x).__name__, len(x))
    r = repr(x)
    return r if len(r) <= 24 else r[:21] + "..."

def _sig(args):
    return ", ".join(_sig_one(a) for a in args)

_signatures = [_sig(args) for args in _tests]
_asarray, _allclose, _array_equal = np.asarray, np.allclose, np.array_equal
_issubdtype, _number, _integer, _bool = np.issubdtype, np.number, np.integer, np.bool_
_rtol, _atol = payload["rtol"], payload["atol"]

def _equal(got, exp):
    """Strict comparison: identical structure and shape; exact for ints, allclose for floats."""
    if isinstance(exp, tuple):
        if not isinstance(got, (tuple, list)) or len(got) != len(exp):
            return False, "expected a %d-tuple, got %r" % (len(exp), type(got).__name__)
        for i, (g, e) in enumerate(zip(got, exp)):
            ok, msg = _equal(g, e)
            if not ok:
                return False, "element %d: %s" % (i, msg)
        return True, ""
    try:
        g = _asarray(got)
        e = _asarray(exp)
    except Exception as err:
        return False, "output not array-like: %r" % (err,)
    if g.shape != e.shape:
        return False, "shape mismatch: got %s, expected %s" % (g.shape, e.shape)
    if not (_issubdtype(g.dtype, _number) or g.dtype == _bool):
        return False, "non-numeric output dtype %s" % (g.dtype,)
    if e.size == 0:
        return True, ""
    if _issubdtype(e.dtype, _integer) and _issubdtype(g.dtype, _integer):
        ok = bool(_array_equal(g, e))
    else:
        ok = bool(_allclose(g.astype(float), e.astype(float), rtol=_rtol, atol=_atol, equal_nan=True))
    return ok, ("" if ok else "values differ from reference")

# ---------------------------------------------------------------- close the gate
_lim = payload.get("memory_limit_bytes")
if _lim:
    try:
        import resource
        resource.setrlimit(resource.RLIMIT_AS, (_lim, _lim))
    except Exception:
        pass

class _BlockedSocket:
    def __new__(cls, *args, **kwargs):
        _deny("socket.socket")()

_socket_mod.socket = _BlockedSocket
_socket_mod.SocketType = _BlockedSocket
for _name in ("create_connection", "create_server", "socketpair", "fromfd", "getaddrinfo",
              "gethostbyname", "gethostbyname_ex", "gethostbyaddr", "getnameinfo"):
    if hasattr(_socket_mod, _name):
        setattr(_socket_mod, _name, _deny("socket." + _name))
if hasattr(_socket_mod, "_socket"):
    del _socket_mod._socket

_BLOCKED_ROOTS = {
    "_socket", "urllib", "urllib3", "http", "ftplib", "smtplib", "poplib", "imaplib", "telnetlib",
    "nntplib", "ssl", "_ssl", "socketserver", "xmlrpc", "asyncio", "selectors", "select",
    "subprocess", "_posixsubprocess", "_winapi", "multiprocessing", "_multiprocessing",
    "concurrent", "ctypes", "_ctypes", "requests", "httpx", "aiohttp", "webbrowser", "pty",
}

class _ImportGate:
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in _BLOCKED_ROOTS:
            _VIOLATIONS.append("import " + name)
            raise ImportError("import of '%s' is disabled inside the Hypershock offline lab" % name)
        return None

sys.meta_path.insert(0, _ImportGate())
for _mod in list(sys.modules):
    if _mod.split(".")[0] in _BLOCKED_ROOTS:
        del sys.modules[_mod]

for _name in ("system", "popen", "fork", "forkpty", "kill", "killpg", "startfile",
              "execv", "execve", "execl", "execle", "execlp", "execlpe", "execvp", "execvpe",
              "spawnl", "spawnle", "spawnlp", "spawnlpe", "spawnv", "spawnve", "spawnvp", "spawnvpe",
              "posix_spawn", "posix_spawnp", "remove", "unlink", "rmdir", "removedirs",
              "rename", "renames", "replace", "truncate", "chmod", "symlink", "link"):
    if hasattr(os, _name):
        setattr(os, _name, _deny("os." + _name))

_real_open = builtins.open
def _guarded_open(file, mode="r", *args, **kwargs):
    if any(c in mode for c in "wax+"):
        _deny("open(..., %r)" % (mode,))()
    return _real_open(file, mode, *args, **kwargs)
builtins.open = _guarded_open
io.open = _guarded_open
_real_os_open = os.open
def _guarded_os_open(path, flags, *args, **kwargs):
    if flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_APPEND | os.O_TRUNC):
        _deny("os.open for writing")()
    return _real_os_open(path, flags, *args, **kwargs)
os.open = _guarded_os_open

# ---------------------------------------------------------------- run candidate
result = {
    "syntax_ok": False, "error": None, "tests_passed": 0, "tests_total": len(_tests),
    "timings_ms": None, "passed": False, "test_results": [],
}

def _finish():
    result["security_violation"] = bool(_VIOLATIONS)
    result["violations"] = _VIOLATIONS[:8]
    if _VIOLATIONS:
        result["passed"] = False
    _result_fh.write(json.dumps(result))
    _result_fh.flush()
    _result_fh.close()

def _describe(err):
    return "%s: %s" % (type(err).__name__, str(err)[:300])

try:
    _code = compile(payload["candidate"], "<candidate>", "exec")
except (SyntaxError, ValueError) as err:
    result["error"] = _describe(err)
    _finish()
    raise SystemExit(0)
result["syntax_ok"] = True

_ns = {"__name__": "__candidate__"}
try:
    exec(_code, _ns)
    fn = _ns.get(payload["entry_point"])
    if not callable(fn):
        raise NameError("candidate does not define a function named %r" % payload["entry_point"])

    # Run every test (no early exit) so partially-correct code earns partial credit.
    for i, (args, exp) in enumerate(zip(_tests, _expected)):
        entry = {"input": _signatures[i], "ok": False, "error": None}
        result["test_results"].append(entry)
        try:
            got = fn(*_deepcopy(args))
        except BaseException as err:
            if isinstance(err, (KeyboardInterrupt, SystemExit)):
                raise
            entry["error"] = "raised " + _describe(err)
            result["error"] = result["error"] or "test %d %s" % (i, entry["error"])
            continue
        ok, msg = _equal(got, exp)
        if not ok:
            entry["error"] = msg
            result["error"] = result["error"] or "test %d failed: %s" % (i, msg)
            continue
        entry["ok"] = True
        result["tests_passed"] += 1

    if result["tests_passed"] == len(_tests) and not _VIOLATIONS:
        for _ in range(payload["warmup"]):
            fn(*_deepcopy(_bench_args))
        times = []
        for _ in range(payload["runs"]):
            a = _deepcopy(_bench_args)
            t0 = _perf()
            fn(*a)
            times.append((_perf() - t0) * 1000.0)
        result["timings_ms"] = times
        result["passed"] = True
except SystemExit:
    result["error"] = result["error"] or "candidate called exit()"
except BaseException as err:
    result["error"] = result["error"] or _describe(err)
_finish()
'''


@dataclass
class LabResult:
    passed: bool = False
    syntax_ok: bool = False
    timed_out: bool = False
    security_violation: bool = False
    violations: List[str] = field(default_factory=list)
    exit_code: Optional[int] = None
    tests_passed: int = 0
    tests_total: int = 0
    error: Optional[str] = None
    stdout: str = ""
    stderr: str = ""
    median_ms: Optional[float] = None
    min_ms: Optional[float] = None
    peak_ms: Optional[float] = None  # slowest timed run
    wall_time_s: float = 0.0
    test_results: List[dict] = field(default_factory=list)  # per hidden test: {input, ok, error}

    def to_dict(self) -> dict:
        return asdict(self)


PARTIAL_CREDIT_WEIGHT = 0.30


def compute_reward(result: LabResult, baseline_ms: Optional[float]) -> float:
    """Shaped, verifiable reward.

    0.0                                    syntax error, crash before any test, timeout, security violation
    0.30 * passed/total                    some (not all) hidden tests pass
    1.0 + min(2, log2(baseline/candidate)) all hidden tests pass

    The 0.30 cap keeps "almost right" strictly below "right but slow" (1.0), so partial
    credit gives GRPO a gradient toward correctness without rewarding edge-case bugs.
    A test that raises counts as a failed test, not a crash.
    """
    if result.timed_out or result.security_violation or not result.syntax_ok:
        return 0.0
    if result.tests_total == 0 or result.tests_passed == 0:
        return 0.0
    if not result.passed or result.tests_passed != result.tests_total:
        return PARTIAL_CREDIT_WEIGHT * result.tests_passed / result.tests_total
    reward = 1.0
    if baseline_ms is not None and result.median_ms is not None:
        candidate_ms = max(result.median_ms, 1e-6)
        reward += min(2.0, math.log2(max(1.0, baseline_ms / candidate_ms)))
    return reward


def speedup_of(result: LabResult, baseline_ms: Optional[float]) -> Optional[float]:
    if not result.passed or baseline_ms is None or result.median_ms is None:
        return None
    return baseline_ms / max(result.median_ms, 1e-6)


_TAIL = 4000


class OfflineLabSandbox:
    """Runs candidate solutions for curriculum tasks in an air-gapped subprocess."""

    def __init__(
        self,
        timeout: float = 3.0,
        warmup: int = 5,
        runs: int = 20,
        calibration_timeout: float = 60.0,
        memory_limit_bytes: Optional[int] = 4 * 1024**3,
        python_executable: Optional[str] = None,
    ):
        self.timeout = timeout
        self.warmup = warmup
        self.runs = runs
        self.calibration_timeout = calibration_timeout
        self.memory_limit_bytes = memory_limit_bytes
        self.python = python_executable or sys.executable
        self._baselines: Dict[str, float] = {}

    # ---- low level ---------------------------------------------------------
    def _env(self) -> Dict[str, str]:
        env = {
            "PYTHONHASHSEED": "0",
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONIOENCODING": "utf-8",
            # One BLAS thread: stable timings, and the candidate can't hog the GPU box.
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
        }
        for key in ("SYSTEMROOT", "SystemRoot", "WINDIR", "PATH", "TEMP", "TMP"):  # Windows needs these
            if key in os.environ:
                env[key] = os.environ[key]
        return env

    def run(self, task: "Task", code: str, timeout: Optional[float] = None) -> LabResult:
        timeout = self.timeout if timeout is None else timeout
        payload = {
            "candidate": code,
            "reference": task.reference,
            "inputs": task.inputs,
            "entry_point": task.entry_point,
            "rtol": task.rtol,
            "atol": task.atol,
            "warmup": self.warmup,
            "runs": self.runs,
            "memory_limit_bytes": self.memory_limit_bytes if sys.platform.startswith("linux") else None,
        }
        with tempfile.TemporaryDirectory(prefix="hypershock_lab_") as tmp:
            runner = os.path.join(tmp, "_lab_runner.py")
            payload_path = os.path.join(tmp, "payload.json")
            result_path = os.path.join(tmp, "result.json")
            with open(runner, "w", encoding="utf-8") as f:
                f.write(_RUNNER_SOURCE)
            with open(payload_path, "w", encoding="utf-8") as f:
                json.dump(payload, f)

            out = LabResult()
            t0 = time.perf_counter()
            try:
                proc = subprocess.run(
                    [self.python, "-I", runner, payload_path, result_path],
                    cwd=tmp,
                    env=self._env(),
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=timeout,
                )
            except subprocess.TimeoutExpired as exc:
                out.wall_time_s = time.perf_counter() - t0
                out.timed_out = True
                out.syntax_ok = _compiles(code)
                out.error = f"timed out after {timeout:.1f}s"
                out.stdout = _as_text(exc.stdout)[-_TAIL:]
                out.stderr = _as_text(exc.stderr)[-_TAIL:]
                return out
            out.wall_time_s = time.perf_counter() - t0
            out.exit_code = proc.returncode
            out.stdout = proc.stdout[-_TAIL:]
            out.stderr = proc.stderr[-_TAIL:]

            try:
                with open(result_path, "r", encoding="utf-8") as f:
                    data = json.loads(f.read() or "null")
            except (OSError, json.JSONDecodeError):
                data = None
            if not isinstance(data, dict):
                out.syntax_ok = _compiles(code)
                out.error = f"sandbox process exited with code {proc.returncode} without a result"
                return out

        out.syntax_ok = bool(data.get("syntax_ok"))
        out.security_violation = bool(data.get("security_violation"))
        out.violations = list(data.get("violations") or [])
        out.tests_passed = int(data.get("tests_passed", 0))
        out.tests_total = int(data.get("tests_total", 0))
        out.test_results = list(data.get("test_results") or [])
        out.error = data.get("error")
        out.passed = bool(data.get("passed")) and proc.returncode == 0 and not out.security_violation
        times = data.get("timings_ms")
        if out.passed and times:
            ts = sorted(times)
            out.median_ms = ts[len(ts) // 2] if len(ts) % 2 else 0.5 * (ts[len(ts) // 2 - 1] + ts[len(ts) // 2])
            out.min_ms = ts[0]
            out.peak_ms = ts[-1]
        return out

    # ---- task level --------------------------------------------------------
    def baseline_ms(self, task: "Task") -> float:
        """Median runtime of the slow reference on this machine (measured once, cached)."""
        if task.name not in self._baselines:
            res = self.run(task, task.reference, timeout=self.calibration_timeout)
            if not res.passed or res.median_ms is None:
                raise RuntimeError(f"reference for task {task.name!r} failed calibration: {res.error}\n{res.stderr}")
            self._baselines[task.name] = res.median_ms
            task.baseline_ms = res.median_ms
        return self._baselines[task.name]

    def evaluate(self, task: "Task", code: Optional[str]) -> dict:
        """Run + score. ``code=None`` (nothing extracted) scores 0 without spawning."""
        if code is None:
            res = LabResult(error="no python code block found in completion")
        else:
            res = self.run(task, code)
        baseline = self.baseline_ms(task) if res.passed else self._baselines.get(task.name)
        return {
            "result": res,
            "reward": compute_reward(res, baseline),
            "speedup": speedup_of(res, baseline),
            "baseline_ms": baseline,
        }


def _compiles(code: str) -> bool:
    try:
        compile(code, "<candidate>", "exec")
        return True
    except (SyntaxError, ValueError):
        return False


def _as_text(x) -> str:
    if x is None:
        return ""
    return x.decode("utf-8", "replace") if isinstance(x, bytes) else x
