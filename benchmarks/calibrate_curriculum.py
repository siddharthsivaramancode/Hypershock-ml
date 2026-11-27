"""Measure every curriculum reference in the offline lab on this machine.

Checks that each slow reference passes its own hidden tests inside the sandbox
and prints its baseline runtime (median of 20 timed runs after 5 warmups).

Usage:  python benchmarks/calibrate_curriculum.py
"""

from hypershock.curriculum import TASKS
from hypershock.lab import OfflineLabSandbox


def main():
    lab = OfflineLabSandbox()
    print(f"{'task':<22} {'split':<6} {'tests':>5} {'baseline':>11} {'peak':>9} {'wall':>7}")
    for task in TASKS:
        res = lab.run(task, task.reference, timeout=lab.calibration_timeout)
        status = f"{res.tests_passed}/{res.tests_total}"
        if not res.passed:
            print(f"{task.name:<22} {task.split:<6} {status:>5}  FAILED: {res.error}\n{res.stderr}")
            continue
        print(f"{task.name:<22} {task.split:<6} {status:>5} {res.median_ms:>9.2f}ms {res.peak_ms:>7.2f}ms "
              f"{res.wall_time_s:>6.2f}s")


if __name__ == "__main__":
    main()
