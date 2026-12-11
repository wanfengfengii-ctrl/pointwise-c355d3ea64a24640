"""Durable local schedule book for an integer timeline of 10**12 units.

Storage layout inside the schedule directory (created on first open):

    manifest.json       current committed descriptor (atomically replaced)
    wal.log             append-only frames after the base snapshot
    lock                exclusive writer lock
    base-<rev>.bin      base snapshot of the writer state (after compact)
    snap-<rev>.bin      pinned historical revision snapshots

WAL frame layout (little-endian)::

    MAGIC 4 | TYPE 1 | LEN 4 (payload bytes) | PAYLOAD | CRC32 4

A frame is only accepted when its length and CRC match, so a torn tail from
a hard stop is ignored and all fully-written frames are replayed.

Durability strategy: each replace frame is appended and flushed immediately
(so SIGKILL/process crash loses nothing the caller was told about);
snapshots and the manifest are fsynced plus atomically renamed, which is
what keeps retained revisions and compaction safe across hard stops.
"""

import fcntl
import json
import os
import struct
import zlib

from .treap import IntervalTreap, TIMELINE_MAX

MAGIC = b"SCED"
WAL_NAME = "wal.log"
MANIFEST_NAME = "manifest.json"
LOCK_NAME = "lock"

FRAME_REPLACE = 1
FRAME_RETAIN = 2
FRAME_RELEASE = 3
FRAME_COMPACT = 4

SNAP_MAGIC = b"SCSN"
SNAP_VERSION = 1

# manifest uses: index 0 is the empty sentinel, real use ids start at 1.
EMPTY_SENTINEL = ""
MAX_USES = 64

# --------------------------------------------------------------------- helpers


def _is_int(x):
    return isinstance(x, int) and not isinstance(x, bool)


def _fsync_dir(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _atomic_write(path, data):
    """Write data to path with fsync + atomic rename; directory is fsynced."""
    directory = os.path.dirname(path) or "."
    tmp = os.path.join(directory, ".tmp-" + os.path.basename(path)
                       + "-" + str(os.getpid()))
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    _fsync_dir(directory)


def _snap_path(directory, revision):
    return os.path.join(directory, "snap-%d.bin" % revision)


def _base_path(directory, revision):
    return os.path.join(directory, "base-%d.bin" % revision)


def _encode_snapshot(revision, treap, use_names):
    parts = [struct.pack("<4sHQQI", SNAP_MAGIC, SNAP_VERSION,
                         TIMELINE_MAX, revision, len(use_names))]
    for name in use_names:
        nb = name.encode("utf-8")
        parts.append(struct.pack("<H", len(nb)))
        parts.append(nb)
    runs = treap.to_runs_list()
    parts.append(struct.pack("<Q", len(runs)))
    for s, e, u in runs:
        parts.append(struct.pack("<QQH", s, e, u))
    return b"".join(parts)


def _decode_snapshot(data):
    """Return (revision, IntervalTreap, use_names list)."""
    hdr = struct.Struct("<4sHQQI")
    magic, ver, tmax, revision, n_uses = hdr.unpack_from(data, 0)
    off = hdr.size
    if magic != SNAP_MAGIC or ver != SNAP_VERSION or tmax != TIMELINE_MAX:
        raise ValueError("corrupt snapshot")
    use_names = []
    for _ in range(n_uses):
        (nlen,) = struct.unpack_from("<H", data, off)
        off += 2
        use_names.append(data[off:off + nlen].decode("utf-8"))
        off += nlen
    (nruns,) = struct.unpack_from("<Q", data, off)
    off += 8
    run_struct = struct.Struct("<QQH")
    runs = []
    for _ in range(nruns):
        s, e, u = run_struct.unpack_from(data, off)
        off += run_struct.size
        runs.append((s, e, u))
    if off != len(data):
        raise ValueError("corrupt snapshot")
    treap = IntervalTreap.from_runs(runs)
    return revision, treap, use_names


# --------------------------------------------------------------------- schedule


class _BaseSchedule:
    def __init__(self, path):
        self.path = os.path.abspath(path)
        self.closed = False

    # read-only handles reject every mutating call
    def replace(self, start, stop, use):
        raise OSError("schedule opened read-only")

    def retain(self):
        raise OSError("schedule opened read-only")

    def release(self, revision):
        raise OSError("schedule opened read-only")

    def compact(self):
        raise OSError("schedule opened read-only")

    def close(self):
        self.closed = True
        return None

    # shared read implementation
    def at(self, t):
        if not _is_int(t):
            raise ValueError("t must be an integer")
        if t < 0 or t >= TIMELINE_MAX:
            raise ValueError("t out of timeline bounds")
        uid = self.treap.at(t)
        return None if uid == 0 else self.use_names[uid]

    def summary(self, start, stop):
        if not (_is_int(start) and _is_int(stop)):
            raise ValueError("start/stop must be integers")
        if start < 0 or stop > TIMELINE_MAX or start > stop:
            raise ValueError("range out of timeline bounds")
        if start == stop:
            return {}
        raw = self.treap.summary(start, stop)
        result = {}
        names = self.use_names
        for uid, (length, first) in raw.items():
            result[None if uid == 0 else names[uid]] = (length, first)
        return result

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False


class ReadOnlySchedule(_BaseSchedule):
    """Handle on one confirmed historical revision."""

    def __init__(self, path, revision, snap_data):
        super().__init__(path)
        rev, treap, use_names = _decode_snapshot(snap_data)
        if rev != revision:
            raise KeyError(revision)
        self.revision = revision
        self.treap = treap
        self.use_names = use_names


class Schedule(_BaseSchedule):
    def __init__(self, path):
        super().__init__(path)
        os.makedirs(self.path, exist_ok=True)
        self._lock_f = open(os.path.join(self.path, LOCK_NAME), "a+b")
        try:
            fcntl.flock(self._lock_f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            self._lock_f.close()
            raise OSError("schedule is already open for writing: %s" % path)

        self.treap = None
        self.use_names = [EMPTY_SENTINEL]  # id -> name; id 0 is empty
        self.revision = 0
        self.base_revision = 0
        self.retained = {}   # revision -> snapshot file name
        self.wal = None
        self._open_storage()

    # ----------------------------------------------------------- open/recovery
    def _open_storage(self):
        manifest_path = os.path.join(self.path, MANIFEST_NAME)
        wal_path = os.path.join(self.path, WAL_NAME)
        if not os.path.exists(manifest_path):
            # brand new schedule
            self.treap = IntervalTreap.from_runs(
                [(0, TIMELINE_MAX, 0)])
            self.wal = open(wal_path, "ab", buffering=0)
            self._write_manifest()
            return

        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)
        self.base_revision = manifest["base_revision"]
        # replay starts from the base revision; frames at or below it are
        # already represented by the base snapshot and must be skipped.
        self.revision = self.base_revision
        # JSON object keys are strings; normalise revision keys back to ints.
        self.retained = {int(rev): name
                         for rev, name in manifest["retained"].items()}
        self.use_names = list(manifest["uses"])

        base_name = manifest.get("base")
        if base_name:
            with open(os.path.join(self.path, base_name), "rb") as f:
                rev, treap, names = _decode_snapshot(f.read())
            if rev != self.base_revision:
                raise ValueError("corrupt manifest: base revision mismatch")
            self.treap = treap
            # the base already names every use known at that revision
            self.use_names = names
        else:
            self.treap = IntervalTreap.from_runs(
                [(0, TIMELINE_MAX, 0)])

        wal_suffix = b""
        if os.path.exists(wal_path):
            start_off, valid_end = self._replay_wal(wal_path)
            with open(wal_path, "rb") as f:
                f.seek(start_off)
                # keep only valid post-base frames; drop the torn tail
                wal_suffix = f.read(valid_end - start_off)

        # Clean leftover temp files from a hard-stopped atomic operation.
        for name in os.listdir(self.path):
            if name.startswith(".tmp-"):
                try:
                    os.unlink(os.path.join(self.path, name))
                except OSError:
                    pass

        # Rewrite the WAL so the next reopen never re-applies frames that
        # were already replayed here (and strips any torn tail for good).
        with open(wal_path, "wb") as f:
            f.write(wal_suffix)
            f.flush()
            os.fsync(f.fileno())
        self.wal = open(wal_path, "ab", buffering=0)
        # Re-converge the manifest so recovered state is durably described.
        self._write_manifest()

    def _replay_wal(self, wal_path):
        """Replay valid frames after the base revision.

        Returns the byte offset in the WAL at which post-base frames begin,
        plus the offset just past the last valid frame, so the caller can
        discard both already-checkpointed prefixes and any torn tail.
        """
        hdr = struct.Struct("<4sBI")
        with open(wal_path, "rb") as f:
            data = f.read()
        pos = 0
        n = len(data)
        post_base_start = None
        valid_end = 0
        while pos < n:
            if n - pos < hdr.size:
                break  # torn header
            magic, ftype, plen = hdr.unpack_from(data, pos)
            if magic != MAGIC:
                break  # torn/garbage tail: stop here
            frame_end = pos + hdr.size + plen + 4
            if frame_end > n:
                break  # truncated frame
            payload = data[pos + hdr.size:pos + hdr.size + plen]
            (crc,) = struct.unpack_from("<I", data, frame_end - 4)
            if zlib.crc32(payload) & 0xFFFFFFFF != crc:
                break  # torn frame: the rest cannot be trusted
            # Frames already folded into the base snapshot are skipped.
            folded = False
            if ftype == FRAME_REPLACE:
                (frame_rev,) = struct.unpack_from("<Q", payload, 0)
                if frame_rev <= self.base_revision:
                    folded = True
            if not folded:
                if post_base_start is None:
                    post_base_start = pos
                self._apply_frame(ftype, payload)
                valid_end = frame_end
            pos = frame_end
        return (post_base_start if post_base_start is not None else 0,
                valid_end)

    def _apply_frame(self, ftype, payload):
        if ftype == FRAME_REPLACE:
            # payload: rev(Q) lo(Q) hi(Q) namelen(H) name(bytes)
            head = struct.Struct("<QQQH")
            rev, lo, hi, nlen = head.unpack_from(payload, 0)
            name = payload[head.size:head.size + nlen].decode("utf-8")
            if rev != self.revision + 1:
                raise ValueError("WAL revision gap")
            if head.size + nlen != len(payload):
                raise ValueError("corrupt replace frame")
            uid = self._resolve_use(None if name == "" else name)
            self.treap.assign(lo, hi, uid)
            self.revision = rev
        elif ftype == FRAME_RETAIN:
            (rev,) = struct.unpack("<Q", payload)
            if rev > self.revision:
                raise ValueError("WAL retain of unknown revision")
            # snapshot file existence is checked through the manifest
            name = "snap-%d.bin" % rev
            if not os.path.exists(os.path.join(self.path, name)):
                raise ValueError("missing retained snapshot %d" % rev)
            self.retained[rev] = name
        elif ftype == FRAME_RELEASE:
            (rev,) = struct.unpack("<Q", payload)
            self.retained.pop(rev, None)
        elif ftype == FRAME_COMPACT:
            base_rev, rev = struct.unpack("<QQ", payload)
            if base_rev != self.revision or rev != self.revision:
                raise ValueError("corrupt compact frame")
            # state itself is unchanged by compaction
        else:
            raise ValueError("unknown WAL frame type")

    # ------------------------------------------------------------- manifest IO
    def _manifest(self):
        base = ("base-%d.bin" % self.base_revision
                if self.base_revision else None)
        return {
            "format": "screening-schedule-1",
            "revision": self.revision,
            "base_revision": self.base_revision,
            "base": base,
            "uses": self.use_names,
            "retained": self.retained,
        }

    def _write_manifest(self):
        path = os.path.join(self.path, MANIFEST_NAME)
        _atomic_write(path, json.dumps(self._manifest(),
                                       separators=(",", ":")).encode("utf-8"))

    def _append_frame(self, ftype, payload):
        frame = MAGIC + struct.pack("<BI", ftype, len(payload)) + payload
        frame += struct.pack("<I", zlib.crc32(payload) & 0xFFFFFFFF)
        # Unbuffered file: the frame reaches the kernel page cache at once,
        # so a hard process stop never loses a confirmed operation. fsync is
        # reserved for snapshot/manifest durability and for close().
        self.wal.write(frame)
        self.wal.flush()

    # --------------------------------------------------------------- mutations
    def _resolve_use(self, use):
        if use is None:
            return 0
        if not isinstance(use, str):
            raise ValueError("use must be a short string or None")
        if len(use.encode("utf-8")) > 255 or use == "":
            raise ValueError("invalid use string")
        names = self.use_names
        try:
            return names.index(use)
        except ValueError:
            if len(names) >= MAX_USES + 1:
                raise ValueError("at most %d distinct uses are supported"
                                 % MAX_USES)
            uid = len(names)
            names.append(use)
            return uid

    def replace(self, start, stop, use):
        if self.closed:
            raise ValueError("schedule is closed")
        if not (_is_int(start) and _is_int(stop)):
            raise ValueError("start/stop must be integers")
        if start < 0 or stop > TIMELINE_MAX or start >= stop:
            raise ValueError("replace range out of bounds or empty")
        uid = self._resolve_use(use)
        new_rev = self.revision + 1
        # The frame carries the use *name* (empty string for the empty use)
        # so recovery can rebuild the id->name mapping without the manifest.
        name = ("" if uid == 0 else self.use_names[uid]).encode("utf-8")
        payload = struct.pack("<QQQH", new_rev, start, stop,
                              len(name)) + name
        # append the durable record first; only then mutate in-memory state
        self._append_frame(FRAME_REPLACE, payload)
        self.treap.assign(start, stop, uid)
        self.revision = new_rev
        return new_rev

    def retain(self):
        if self.closed:
            raise ValueError("schedule is closed")
        rev = self.revision
        if rev in self.retained:
            return rev
        name = "snap-%d.bin" % rev
        target = os.path.join(self.path, name)
        if not os.path.exists(target):
            data = _encode_snapshot(rev, self.treap, self.use_names)
            _atomic_write(target, data)
        # durable intent before the manifest advertises the revision
        self._append_frame(FRAME_RETAIN, struct.pack("<Q", rev))
        self.retained[rev] = name
        self._write_manifest()
        return rev

    def release(self, revision):
        if self.closed:
            raise ValueError("schedule is closed")
        if not _is_int(revision):
            raise ValueError("revision must be an integer")
        if revision not in self.retained:
            raise KeyError(revision)
        name = self.retained.pop(revision)
        self._append_frame(FRAME_RELEASE, struct.pack("<Q", revision))
        self._write_manifest()
        # only now may data exclusive to that revision be retired
        try:
            os.unlink(os.path.join(self.path, name))
            _fsync_dir(self.path)
        except FileNotFoundError:
            pass
        return None

    def compact(self):
        if self.closed:
            raise ValueError("schedule is closed")
        rev = self.revision
        base_name = "base-%d.bin" % rev
        base_target = os.path.join(self.path, base_name)
        data = _encode_snapshot(rev, self.treap, self.use_names)
        # 1. durable new base snapshot (not yet referenced by the manifest)
        _atomic_write(base_target, data)

        wal_path = os.path.join(self.path, WAL_NAME)
        new_wal = wal_path + ".new"
        compact_payload = struct.pack("<QQ", rev, rev)
        frame = MAGIC + struct.pack("<BI", FRAME_COMPACT,
                                    len(compact_payload)) + compact_payload
        frame += struct.pack("<I",
                             zlib.crc32(compact_payload) & 0xFFFFFFFF)
        # 2. stage the replacement WAL under a temp name; the live WAL is
        #    untouched so a crash here leaves a fully recoverable old state.
        with open(new_wal, "wb") as f:
            f.write(frame)
            f.flush()
            os.fsync(f.fileno())

        old_base = self.base_revision
        old_base_name = ("base-%d.bin" % old_base
                         if old_base and old_base != rev else None)

        # 3. commit the manifest to the new base first.  After this point the
        #    old WAL is redundant (every one of its frames is <= rev) but
        #    still present and internally consistent.
        self.base_revision = rev
        self._write_manifest()

        # 4. now swap in the compact WAL and reopen the append handle.
        os.replace(new_wal, wal_path)
        _fsync_dir(self.path)
        self.wal.close()
        self.wal = open(wal_path, "ab", buffering=0)

        # 5. retire the previous base only after the new one is committed.
        if old_base_name:
            try:
                os.unlink(os.path.join(self.path, old_base_name))
                _fsync_dir(self.path)
            except FileNotFoundError:
                pass
        return None

    def close(self):
        if self.closed:
            return None
        try:
            self.wal.flush()
            os.fsync(self.wal.fileno())
            self.wal.close()
            fcntl.flock(self._lock_f.fileno(), fcntl.LOCK_UN)
        finally:
            self._lock_f.close()
            self.closed = True
        return None


def open_schedule(path, revision=None):
    """Open the schedule at ``path``.

    Without a revision the current book is opened read-write (created if it
    does not exist).  With a revision the corresponding pinned historical
    revision is opened read-only.
    """
    if revision is not None:
        if not _is_int(revision):
            raise ValueError("revision must be an integer")
        directory = os.path.abspath(path)
        manifest_path = os.path.join(directory, MANIFEST_NAME)
        if not os.path.exists(manifest_path):
            raise KeyError(revision)
        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)
        retained = manifest.get("retained", {})
        name = retained.get(str(revision))
        if name is None:
            raise KeyError(revision)
        snap = os.path.join(directory, name)
        if not os.path.exists(snap):
            raise KeyError(revision)
        with open(snap, "rb") as f:
            data = f.read()
        return ReadOnlySchedule(directory, revision, data)
    return Schedule(path)
