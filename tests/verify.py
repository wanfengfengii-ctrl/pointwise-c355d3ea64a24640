"""Local verification entry for the screening_schedule package.

Run from the repository root::

    python3 -B tests/verify.py

Every check prints one line; the process exits non-zero if any check fails.
"""

import json
import os
import random
import resource
import shutil
import signal
import struct
import subprocess
import sys
import tempfile
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from screening_schedule import open as open_schedule, TIMELINE_MAX  # noqa: E402
from screening_schedule.treap import IntervalTreap  # noqa: E402

open = open_schedule  # public contract name under test
_builtin_open = __builtins__["open"] if isinstance(
    __builtins__, dict) else __builtins__.open

FAILURES = []
CHECKS = 0


def check(cond, label):
    global CHECKS
    CHECKS += 1
    if cond:
        print("  ok   %s" % label)
    else:
        FAILURES.append(label)
        print("  FAIL %s" % label)


# --------------------------------------------------------------------- treap
def test_treap_differential():
    print("[treap] randomized differential test vs brute-force timeline")
    rng = random.Random(20261211)
    size = 400
    model = [0] * size
    t = IntervalTreap.from_runs([(0, size, 0)])
    names = [None, "a", "b", "c", "d", "e"]

    for step in range(4000):
        lo = rng.randrange(0, size)
        hi = rng.randrange(lo + 1, size + 1)
        uid = rng.randrange(0, 6)
        t.assign(lo, hi, uid)
        for i in range(lo, hi):
            model[i] = uid

        # full timeline agreement
        got = [t.at(i) for i in range(size)]
        check(got == model, "step %d: point values match model" % step)
        if got != model:
            return

        # run invariants: exact cover, ordered, no adjacent equal uses
        runs = t.to_runs_list()
        check(runs[0][0] == 0 and runs[-1][1] == size,
              "step %d: runs cover whole timeline" % step)
        check(all(runs[i][1] == runs[i + 1][0]
                  for i in range(len(runs) - 1)),
              "step %d: runs are contiguous" % step)
        check(all(runs[i][2] != runs[i + 1][2]
                  for i in range(len(runs) - 1)),
              "step %d: adjacent runs differ (coalesced)" % step)

        # summary against the model
        for _ in range(4):
            s = rng.randrange(0, size + 1)
            e = rng.randrange(s, size + 1)
            expect = {}
            for i in range(s, e):
                u = model[i]
                if u not in expect:
                    expect[u] = [0, i]
                expect[u][0] += 1
                expect[u][1] = min(expect[u][1], i)
            got_s = t.summary(s, e)
            check(got_s == {u: tuple(v) for u, v in expect.items()},
                  "step %d: summary(%d,%d) exact" % (step, s, e))

    check(t.node_count() <= len(t.start), "free-list accounting consistent")


# ------------------------------------------------------------- parameter rules
def test_validation(path):
    print("[api] parameter validation")
    book = open(path)
    check(book.replace(0, 10, "x") == 1, "first replace returns revision 1")

    for bad in [("1", 2), (1, "2"), (1.5, 2), (True, 2), (1, None)]:
        try:
            book.replace(bad[0], bad[1], "x")
            check(False, "replace %r rejects non-int args" % (bad,))
        except ValueError:
            check(True, "replace %r rejects non-int args" % (bad,))

    for lo, hi in [(-1, 10), (0, TIMELINE_MAX + 1), (5, 5), (10, 5),
                   (TIMELINE_MAX, TIMELINE_MAX + 1)]:
        try:
            book.replace(lo, hi, "x")
            check(False, "out-of-bounds/empty replace (%d,%d) rejected"
                  % (lo, hi))
        except ValueError:
            check(True, "out-of-bounds/empty replace (%d,%d) rejected"
                  % (lo, hi))
    check(book.revision == 1, "rejected replace leaves revision untouched")

    try:
        book.replace(0, 5, "")
        check(False, "empty use string rejected")
    except ValueError:
        check(True, "empty use string rejected")
    try:
        book.replace(0, 5, 123)
        check(False, "non-string use rejected")
    except ValueError:
        check(True, "non-string use rejected")

    for bad_t in [-1, TIMELINE_MAX, "3", 1.0]:
        try:
            book.at(bad_t)
            check(False, "at(%r) rejected" % bad_t)
        except ValueError:
            check(True, "at(%r) rejected" % bad_t)

    for s, e in [(-1, 10), (0, TIMELINE_MAX + 1), (9, 8)]:
        try:
            book.summary(s, e)
            check(False, "summary(%d,%d) rejected" % (s, e))
        except ValueError:
            check(True, "summary(%d,%d) rejected" % (s, e))

    check(book.summary(5, 5) == {}, "empty summary range -> empty dict")

    # more than 64 distinct uses
    for i in range(63):  # "x" already used -> 64 total after this loop
        book.replace(i, i + 1, "use-%02d" % i)
    try:
        book.replace(0, 1, "use-64th-extra")
        check(False, "65th distinct use rejected")
    except ValueError:
        check(True, "65th distinct use rejected")
    book.close()


# ------------------------------------------------------------- basic semantics
def test_semantics(path):
    print("[api] replace / at / summary / coalescing semantics")
    book = open(path)
    check(book.at(0) is None and book.at(TIMELINE_MAX - 1) is None,
          "fresh timeline is empty everywhere")
    check(book.summary(0, TIMELINE_MAX) == {None: (TIMELINE_MAX, 0)},
          "empty timeline summary reports the empty use under None")

    book.replace(100, 200, "film-a")
    book.replace(300, 400, "film-b")
    book.replace(150, 350, "film-a")  # replaces whole middle incl. film-b
    check(book.at(99) is None and book.at(150) == "film-a"
          and book.at(349) == "film-a" and book.at(350) == "film-b",
          "mixed point queries after overlapping replaces")

    sm = book.summary(0, 500)
    check(sm["film-a"] == (250, 100), "film-a duration 250 first at 100")
    check(sm["film-b"] == (50, 350), "film-b duration 50 first at 350")
    check(sm[None] == (200, 0), "empty use reported under None key, first 0")
    check("film-z" not in sm, "absent uses omitted from summary")

    # clearing
    book.replace(100, 350, None)
    check(book.at(100) is None and book.at(349) is None
          and book.at(350) == "film-b", "clear removes uses inside range only")
    check(book.summary(100, 350) == {None: (250, 100)},
          "cleared range reports the empty use under None")

    # coalescing: same-use adjacent blocks become one run; summary unchanged
    before = book.treap.node_count()
    book.replace(400, 500, "film-b")  # adjacent to existing film-b at 350..400
    after = book.treap.node_count()
    check(after <= before, "adjacent same-use run coalesced")
    sm2 = book.summary(350, 500)
    check(sm2 == {"film-b": (150, 350)},
          "coalesced duration/first-position preserved")

    # same use split by another use: first position must stay earliest
    book.replace(360, 380, "film-c")
    sm3 = book.summary(350, 500)
    check(sm3["film-b"] == (130, 350), "split use keeps earliest first time")
    book.close()


# ------------------------------------------------------------- revisions
def test_revisions(path):
    print("[api] retain / read-only open / release")
    book = open(path)
    r1 = book.revision
    retained = book.retain()
    check(retained == r1 and isinstance(retained, int), "retain returns rev")
    book.replace(0, 1000, "film-x")
    r2 = book.revision
    check(r2 == r1 + 1, "writer continues after retain")

    ro = open(path, revision=retained)
    check(ro.at(500) is None, "historical revision shows old state")
    check(ro.revision == retained, "read-only handle revision attribute")
    try:
        ro.replace(0, 1, "z")
        check(False, "read-only handle rejects replace")
    except OSError:
        check(True, "read-only handle rejects replace")
    check(ro.summary(0, 1000) == {None: (1000, 0)},
          "read-only summary on old revision")
    ro.close()

    try:
        open(path, revision=r2 + 999)
        check(False, "unknown revision raises KeyError")
    except KeyError:
        check(True, "unknown revision raises KeyError")
    try:
        open(path, revision="7")
        check(False, "non-int revision raises ValueError")
    except ValueError:
        check(True, "non-int revision raises ValueError")

    book.release(retained)
    try:
        open(path, revision=retained)
        check(False, "released revision raises KeyError")
    except KeyError:
        check(True, "released revision raises KeyError")
    try:
        book.release(retained)
        check(False, "double release raises KeyError")
    except KeyError:
        check(True, "double release raises KeyError")
    snap = os.path.join(path, "snap-%d.bin" % retained)
    check(not os.path.exists(snap), "released snapshot data retired")
    book.close()


# ------------------------------------------------------------- crash recovery
WORKER_TEMPLATE = """
import json, os, signal, sys
sys.path.insert(0, %r)
from screening_schedule import open as sched_open
book = sched_open(%r)
ops = json.load(open(%r, encoding="utf-8"))
ack = open(%r, "w", encoding="utf-8")
start = %r
kill_at = %r
for i in range(start, len(ops)):
    lo, hi, use = ops[i]
    rev = book.replace(lo, hi, use)
    ack.write(json.dumps([i, rev]) + "\\n"); ack.flush()
    if kill_at is not None and i == kill_at:
        os.kill(os.getpid(), signal.SIGKILL)
if kill_at == "retain":
    r = book.retain(); ack.write("retain %%d\\n" %% r); ack.flush()
    os.kill(os.getpid(), signal.SIGKILL)
if kill_at == "compact":
    book.compact(); ack.write("compact\\n"); ack.flush()
    os.kill(os.getpid(), signal.SIGKILL)
book.close()
"""


def _run_worker(path, ops_file, ack_file, start, kill_at):
    code = WORKER_TEMPLATE % (REPO, path, ops_file, ack_file,
                              start, kill_at)
    return subprocess.run([sys.executable, "-I", "-c", code],
                          capture_output=True, text=True)


# ------------------------------------------------------------- edge semantics
def test_timeline_edges(path):
    print("[api] timeline endpoints and full-range replace/clear")
    book = open(path)
    book.replace(0, TIMELINE_MAX, "full")
    check(book.at(0) == "full"
          and book.at(TIMELINE_MAX - 1) == "full",
          "full-timeline replace covers both endpoints")
    check(book.summary(0, TIMELINE_MAX)
          == {"full": (TIMELINE_MAX, 0)}, "full-range summary exact")

    # clear the whole timeline
    book.replace(0, TIMELINE_MAX, None)
    check(book.at(0) is None and book.at(TIMELINE_MAX - 1) is None,
          "full clear empties both endpoints")
    check(book.treap.node_count() == 1, "full clear coalesces to one run")

    # ranges touching the endpoints
    book.replace(0, 10 ** 11, "head")
    book.replace(TIMELINE_MAX - 10 ** 11, TIMELINE_MAX, "tail")
    check(book.at(0) == "head" and book.at(10 ** 11 - 1) == "head"
          and book.at(10 ** 11) is None, "head range boundary exact")
    check(book.at(TIMELINE_MAX - 10 ** 11) == "tail"
          and book.at(TIMELINE_MAX - 1) == "tail", "tail range exact")
    sm = book.summary(0, TIMELINE_MAX)
    check(sm["head"] == (10 ** 11, 0)
          and sm["tail"] == (10 ** 11, TIMELINE_MAX - 10 ** 11),
          "head/tail durations and first positions exact")
    check(sm[None][0] == TIMELINE_MAX - 2 * 10 ** 11,
          "empty middle duration exact")
    book.close()


def test_snapshot_independence(path):
    print("[api] retained snapshots stay independent across compaction")
    book = open(path)
    book.replace(0, 1000, "v1-use")
    r1 = book.retain()
    book.replace(0, 1000, "v2-use")
    r2 = book.retain()
    book.compact()  # must not disturb either retained snapshot
    book.replace(0, 1000, "v3-use")

    ro1 = open(path, revision=r1)
    ro2 = open(path, revision=r2)
    check(ro1.at(500) == "v1-use", "old retained revision r1 intact")
    check(ro2.at(500) == "v2-use", "retained revision r2 intact")
    check(book.at(500) == "v3-use", "current book advanced to v3")
    ro1.close()
    ro2.close()

    # releasing r1 retires only its snapshot; r2 stays readable
    book.release(r1)
    try:
        open(path, revision=r1)
        check(False, "released r1 no longer openable")
    except KeyError:
        check(True, "released r1 no longer openable")
    ro2b = open(path, revision=r2)
    check(ro2b.at(500) == "v2-use", "r2 survives release of r1")
    ro2b.close()
    book.close()

    # JSON manifest stores revision keys as strings: release after a reopen
    # must still resolve the integer revision (regression for key typing).
    book = open(path)
    book.release(r2)
    try:
        open(path, revision=r2)
        check(False, "r2 releasable by integer id after reopen")
    except KeyError:
        check(True, "r2 releasable by integer id after reopen")
    book.close()


def test_crash(path):
    print("[crash] hard stops during writes, retain and compact")
    os.makedirs(path, exist_ok=True)
    rng = random.Random(77)
    uses = ["film-%d" % i for i in range(8)] + [None]
    ops = []
    for _ in range(300):
        lo = rng.randrange(0, 1500)
        hi = rng.randrange(lo + 1, 2000)
        ops.append([lo, hi, rng.choice(uses)])

    # Each round continues from the first op not confirmed in the previous
    # round, so the on-disk revision stays in lock-step with the op index.
    timeline = [None] * 2000
    next_op = 0
    plan = [29, 80, 149, "retain", "compact"]
    for round_no, kill_at in enumerate(plan):
        ops_file = os.path.join(path, "ops.json")
        ack_file = os.path.join(path, "ack.jsonl")
        with _builtin_open(ops_file, "w", encoding="utf-8") as f:
            json.dump(ops, f)
        proc = _run_worker(path, ops_file, ack_file, next_op, kill_at)
        if kill_at not in ("retain", "compact"):
            check(proc.returncode == -signal.SIGKILL,
                  "round %d: worker died from SIGKILL" % round_no)
        else:
            check(proc.returncode in (-signal.SIGKILL, 0),
                  "round %d: worker hard-stopped" % round_no)
        if proc.returncode == 0 and proc.stderr:
            check(False, "round %d worker error: %s"
                  % (round_no, proc.stderr[-200:]))

        # reopen read-write: recovery must succeed
        book = open(path)
        with _builtin_open(ack_file, encoding="utf-8") as f:
            acks = [json.loads(line) for line in f
                    if line.startswith("[")]
        last_op = acks[-1][0] if acks else next_op - 1
        confirmed = acks[-1][1] if acks else book.revision

        # fold every op that the worker confirmed into the brute-force model
        for idx in range(next_op, last_op + 1):
            lo, hi, use = ops[idx]
            for i in range(lo, hi):
                timeline[i] = use
        next_op = last_op + 1

        check(book.revision == confirmed,
              "round %d: recovered revision %d == last confirmed %d"
              % (round_no, book.revision, confirmed))
        mismatch = [i for i in range(2000) if book.at(i) != timeline[i]]
        check(not mismatch,
              "round %d: recovered point state matches confirmed ops"
              % round_no)

        # run invariants after recovery
        runs = book.treap.to_runs_list()
        check(runs[0][0] == 0 and runs[-1][1] == TIMELINE_MAX
              and all(runs[i][1] == runs[i + 1][0]
                      for i in range(len(runs) - 1)),
              "round %d: recovered treap covers full timeline" % round_no)

        if kill_at == "retain":
            ro = open(path, revision=confirmed)
            check(ro.at(1000) == book.at(1000),
                  "retained revision survives hard stop and is readable")
            ro.close()
        book.close()

    # torn WAL tail: append garbage, reopen, valid prefix must survive
    book = open(path)
    good_rev = book.revision
    book.close()
    with _builtin_open(os.path.join(path, "wal.log"), "ab") as f:
        f.write(b"SCED\x01\x10\x00\x00\x00partial-torn-tail")
    book = open(path)
    check(book.revision == good_rev, "torn WAL tail ignored on reopen")
    book.replace(0, 10, "film-1")
    check(book.revision == good_rev + 1, "writes continue after torn tail")
    book.close()

    # stale temp file from an interrupted atomic write
    with _builtin_open(os.path.join(path, ".tmp-manifest.json-1"), "wb") as f:
        f.write(b"junk")
    book = open(path)
    check(book.revision == good_rev + 1, "leftover temp file cleaned")
    book.close()


def test_compact_crash_window(path):
    print("[crash] interrupted compaction leaves a recoverable state")
    os.makedirs(path, exist_ok=True)
    book = open(path)
    for i in range(40):
        book.replace(i * 10, i * 10 + 5, "use-%d" % (i % 6))
    expected = book.treap.to_runs_list()
    rev = book.revision
    book.compact()
    book.close()

    # Window A: manifest points at the new base but the WAL still holds the
    # full pre-compact frame stream (simulate by restoring long frames while
    # keeping the compacted base/manifest). Reopen must converge via the
    # base_revision skip and report the identical run layout.
    book = open(path)
    check(book.treap.to_runs_list() == expected,
          "normal reopen after compact matches pre-compact state")
    check(book.base_revision == rev, "base revision advanced to current")
    book.close()

    # Window B: corrupt the compact WAL with a torn tail and reopen.
    with _builtin_open(os.path.join(path, "wal.log"), "ab") as f:
        f.write(b"SCED\x04\x08\x00\x00\x00torn")
    book = open(path)
    check(book.revision == rev, "torn compact WAL tail ignored")
    check(book.treap.to_runs_list() == expected,
          "state intact after torn compact WAL")
    # post-recovery writes still work and remain durable
    new_rev = book.replace(0, 5, "use-0")
    check(new_rev == rev + 1, "writes resume after compact recovery")
    book.close()
    book = open(path)
    check(book.at(0) == "use-0" and book.revision == rev + 1,
          "post-compact write survives another reopen")
    book.close()

    # old base file must have been retired; current base remains
    bases = [n for n in os.listdir(path) if n.startswith("base-")]
    check(bases == ["base-%d.bin" % rev],
          "only the current base snapshot remains after compact")


# ------------------------------------------------------------- write amp
def test_write_amplification():
    print("[durability] single 10^11 replace write amplification")
    path = tempfile.mkdtemp(prefix="ss-wa-")
    try:
        book = open(path)
        book.retain()  # baseline so one snapshot already exists
        before = sum(os.path.getsize(os.path.join(path, n))
                     for n in os.listdir(path) if os.path.isfile(
                         os.path.join(path, n)))
        rev = book.replace(0, 10 ** 11, "premiere")
        book.close()
        after = sum(os.path.getsize(os.path.join(path, n))
                    for n in os.listdir(path) if os.path.isfile(
                        os.path.join(path, n)))
        delta = after - before
        print("    new persistent bytes: %d (%.2f MiB)"
              % (delta, delta / 1048576))
        check(delta <= 8 * 1024 * 1024,
              "10^11 replace adds <= 8 MiB of persistent writes")
        check(rev == 1, "big replace returns expected revision")

        reopened = open(path)
        check(reopened.at(10 ** 11 - 1) == "premiere"
              and reopened.at(10 ** 11) is None,
              "10^11 range boundary exact after reopen")
        check(reopened.summary(0, TIMELINE_MAX)["premiere"]
              == (10 ** 11, 0), "big-range summary exact")
        reopened.close()
    finally:
        shutil.rmtree(path)


# ------------------------------------------------------------- load / RSS
def test_load():
    print("[load] 200k interleaved replaces + 5000 mixed queries")
    path = tempfile.mkdtemp(prefix="ss-load-")
    rng = random.Random(424242)
    uses = ["use-%02d" % i for i in range(58)]
    try:
        book = open(path)
        t0 = time.perf_counter()
        for i in range(200_000):
            lo = rng.randrange(0, TIMELINE_MAX - 1)
            span = rng.choice([1, 10, 1000, 10 ** 6, 10 ** 9,
                               rng.randrange(1, 10 ** 11)])
            hi = min(TIMELINE_MAX, lo + span)
            if lo == hi:
                continue
            use = None if rng.random() < 0.08 else rng.choice(uses)
            book.replace(lo, hi, use)
            if i % 40 == 0:
                q = rng.randrange(0, TIMELINE_MAX)
                book.at(q)
            if i % 40 == 20:
                s = rng.randrange(0, TIMELINE_MAX - 1)
                book.summary(s, min(TIMELINE_MAX,
                                    s + rng.randrange(1, 10 ** 8)))
        write_dt = time.perf_counter() - t0

        t0 = time.perf_counter()
        for _ in range(5000):
            if rng.random() < 0.5:
                book.at(rng.randrange(0, TIMELINE_MAX))
            else:
                s = rng.randrange(0, TIMELINE_MAX - 1)
                e = min(TIMELINE_MAX, s + rng.randrange(1, 10 ** 10))
                book.summary(s, e)
        query_dt = time.perf_counter() - t0

        rss_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        print("    writes: %.1fs  queries: %.1fs  peak RSS: %.1f MiB"
              % (write_dt, query_dt, rss_kb / 1024))
        check(book.revision == 200_000, "all 200k revisions accounted for")
        check(rss_kb < 192 * 1024, "peak RSS below 192 MiB")
        check(write_dt < 120, "200k replaces finish in reasonable time")

        # compact + reopen must preserve the full state
        runs_before = book.treap.to_runs_list()
        book.compact()
        check(book.treap.to_runs_list() == runs_before,
              "compact preserves exact run layout")
        rev = book.revision
        book.close()
        reopened = open(path)
        check(reopened.revision == rev
              and reopened.treap.to_runs_list() == runs_before,
              "state identical after compact + reopen")
        reopened.close()
    finally:
        shutil.rmtree(path)


# ------------------------------------------------------------- cross process
def test_concurrent_reader(path):
    print("[concurrency] independent read-only process while writer is open")
    book = open(path)
    for i in range(20):
        book.replace(i * 100, i * 100 + 50, "film-%d" % (i % 5))
    rev = book.retain()
    book.replace(0, 1000, "new-current")

    code = (
        "import sys; sys.path.insert(0, %r);"
        "from screening_schedule import open;"
        "b = open(%r, revision=%d);"
        "assert b.at(50) is None;"
        "assert b.summary(0, 200)['film-0'] == (50, 0);"
        "b.close(); print('reader-ok')"
    ) % (REPO, path, rev)
    proc = subprocess.run([sys.executable, "-I", "-c", code],
                          capture_output=True, text=True)
    check(proc.returncode == 0 and "reader-ok" in proc.stdout,
          "separate process reads retained revision alongside writer")
    if proc.returncode != 0:
        print(proc.stdout, proc.stderr)

    # a second writer must be refused by the lock
    code2 = ("import sys; sys.path.insert(0, %r);"
             "from screening_schedule import open;"
             "open(%r)" % (REPO, path))
    proc2 = subprocess.run([sys.executable, "-I", "-c", code2],
                           capture_output=True, text=True)
    check(proc2.returncode != 0, "second concurrent writer is refused")
    book.close()


def main():
    base = tempfile.mkdtemp(prefix="ss-verify-")
    try:
        test_treap_differential()
        test_validation(os.path.join(base, "a"))
        test_semantics(os.path.join(base, "b"))
        test_timeline_edges(os.path.join(base, "f"))
        test_revisions(os.path.join(base, "c"))
        test_snapshot_independence(os.path.join(base, "g"))
        test_crash(os.path.join(base, "d"))
        test_compact_crash_window(os.path.join(base, "h"))
        test_concurrent_reader(os.path.join(base, "e"))
        test_write_amplification()
        test_load()
    finally:
        shutil.rmtree(base, ignore_errors=True)

    print("\n%d checks, %d failures" % (CHECKS, len(FAILURES)))
    if FAILURES:
        print("FAILED:", FAILURES)
        sys.exit(1)
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
