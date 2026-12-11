"""Runnable business demo for the screening_schedule package.

It exercises the public contract end to end on a fresh schedule directory:

  1. reserve several overlapping ranges of the 10**12-unit integer timeline
  2. point-query moments and summarise a window
  3. retain a historical revision, keep editing the current book, and open
     the old revision read-only from a separate handle
  4. hard-stop a writer mid-flight (SIGKILL in a child process), reopen the
     same directory and show that every confirmed change is recovered

Run from the repository root::

    python3 -B tests/demo.py
"""

import json
import os
import signal
import subprocess
import sys
import tempfile

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from screening_schedule import open, TIMELINE_MAX  # noqa: E402

CRASH_CHILD = """
import os, signal, sys
sys.path.insert(0, %r)
from screening_schedule import open as sched_open
book = sched_open(%r)
for i, (lo, hi, use) in enumerate(%r):
    book.replace(lo, hi, use)
    if i == 2:
        os.kill(os.getpid(), signal.SIGKILL)
book.close()
"""


def main():
    demo_dir = tempfile.mkdtemp(prefix="ss-demo-")
    path = os.path.join(demo_dir, "book")
    print("schedule directory: %s" % path)
    print("timeline: [0, %d)\n" % TIMELINE_MAX)

    book = open(path)

    print("== reserve ranges (each replace returns a new revision) ==")
    r1 = book.replace(10 ** 10, 4 * 10 ** 10, "露天经典场")
    r2 = book.replace(3 * 10 ** 10, 7 * 10 ** 10, "午夜首映场")
    r3 = book.replace(6 * 10 ** 10, 9 * 10 ** 10, "儿童专场")
    print("revisions: %d -> %d -> %d" % (r1, r2, r3))

    print("\n== point queries ==")
    for t in (0, 2 * 10 ** 10, 5 * 10 ** 10, 8 * 10 ** 10):
        print("  at(%d) -> %r" % (t, book.at(t)))

    print("\n== summary of [0, 10^11): use -> (integer duration, first) ==")
    sm = book.summary(0, 10 ** 11)
    for use, (duration, first) in sorted(sm.items(),
                                         key=lambda kv: kv[1][1]):
        print("  %r: duration=%d, first=%d" % (use, duration, first))

    print("\n== retain current revision %d, then reschedule the middle =="
          % book.revision)
    retained = book.retain()
    book.replace(3 * 10 ** 10, 7 * 10 ** 10, "设备检修")
    print("current at(5*10^10) -> %r" % book.at(5 * 10 ** 10))

    history = open(path, revision=retained)
    print("historical rev %d at(5*10^10) -> %r (read-only)"
          % (retained, history.at(5 * 10 ** 10)))
    print("historical summary window: %r"
          % history.summary(10 ** 10, 9 * 10 ** 10))
    history.close()

    print("\n== hard-stop a writer and reopen ==")
    crash_ops = [
        [2 * 10 ** 11, 3 * 10 ** 11, "灾后重映A"],
        [4 * 10 ** 11, 5 * 10 ** 11, "灾后重映B"],
        [6 * 10 ** 11, 7 * 10 ** 11, "灾后重映C"],
        [8 * 10 ** 11, 9 * 10 ** 11, "灾后重映D"],
    ]
    book.close()
    code = CRASH_CHILD % (REPO, path, crash_ops)
    proc = subprocess.run([sys.executable, "-I", "-c", code],
                          capture_output=True, text=True)
    print("child exit code: %d (SIGKILL = -9)" % proc.returncode)

    recovered = open(path)
    print("recovered current revision: %d" % recovered.revision)
    print("  confirmed C range at(6.5*10^11) -> %r"
          % recovered.at(65 * 10 ** 10))
    print("  unconfirmed D range at(8.5*10^11) -> %r"
          % recovered.at(85 * 10 ** 10))
    print("  earlier reservation still intact at(2*10^10) -> %r"
          % recovered.at(2 * 10 ** 10))

    # the retained historical revision survived the crash too
    old = open(path, revision=retained)
    print("  retained revision %d still openable read-only: %r"
          % (retained, old.at(5 * 10 ** 10)))
    old.close()
    recovered.close()

    print("\n== compact and verify the state is unchanged ==")
    book = open(path)
    before = book.treap.to_runs_list()
    book.compact()
    after = book.treap.to_runs_list()
    print("compact preserved %d runs exactly: %s"
          % (len(after), before == after))
    book.close()
    print("\nDEMO COMPLETE")


if __name__ == "__main__":
    main()
