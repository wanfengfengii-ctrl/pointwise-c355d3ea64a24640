"""Randomized treap of half-open runs covering an integer timeline.

Every node stores a run ``[start, stop)`` tagged with a small integer use id
(0 means empty).  The union of all runs is always exactly the whole timeline
``[0, TIMELINE_MAX]`` and runs are ordered with no gaps or overlaps.

Node payloads live in parallel arrays so that a treap with hundreds of
thousands of nodes stays compact (small-int objects are shared by CPython's
small-integer cache, and deleted node slots are recycled through a free list).
"""

import random

TIMELINE_MAX = 10 ** 12


class IntervalTreap:
    __slots__ = ("start", "stop", "use", "left", "right", "prio",
                 "root", "free", "_rng")

    def __init__(self):
        self.start = []
        self.stop = []
        self.use = []
        self.left = []
        self.right = []
        self.prio = []
        self.root = -1
        self.free = []
        self._rng = random.Random()

    # ------------------------------------------------------------------ nodes
    def _alloc(self, start, stop, use):
        free = self.free
        if free:
            i = free.pop()
            self.start[i] = start
            self.stop[i] = stop
            self.use[i] = use
            self.left[i] = -1
            self.right[i] = -1
            self.prio[i] = self._rng.getrandbits(64)
            return i
        i = len(self.start)
        self.start.append(start)
        self.stop.append(stop)
        self.use.append(use)
        self.left.append(-1)
        self.right.append(-1)
        self.prio.append(self._rng.getrandbits(64))
        return i

    def _release_tree(self, node):
        """Return every node of a detached subtree to the free list."""
        if node < 0:
            return
        left, right, free = self.left, self.right, self.free
        stack = [node]
        while stack:
            n = stack.pop()
            l, r = left[n], right[n]
            free.append(n)
            if l >= 0:
                stack.append(l)
            if r >= 0:
                stack.append(r)

    # ------------------------------------------------------------- split/merge
    def split(self, root, key):
        """Split into (starts < key, starts >= key)."""
        if root < 0:
            return -1, -1
        if self.start[root] < key:
            a, b = self.split(self.right[root], key)
            self.right[root] = a
            return root, b
        a, b = self.split(self.left[root], key)
        self.left[root] = b
        return a, root

    def merge(self, a, b):
        if a < 0:
            return b
        if b < 0:
            return a
        if self.prio[a] > self.prio[b]:
            self.right[a] = self.merge(self.right[a], b)
            return a
        self.left[b] = self.merge(a, self.left[b])
        return b

    def _rightmost(self, node):
        while self.right[node] >= 0:
            node = self.right[node]
        return node

    def _leftmost(self, node):
        while self.left[node] >= 0:
            node = self.left[node]
        return node

    def _pop_leftmost(self, root):
        """Remove the leftmost node; return (remaining_tree, node_index)."""
        path = []
        node = root
        while self.left[node] >= 0:
            path.append(node)
            node = self.left[node]
        detached = node
        replacement = self.right[node]
        if path:
            self.left[path[-1]] = replacement
        else:
            root = replacement
        self.left[detached] = -1
        self.right[detached] = -1
        return root, detached

    def _pop_rightmost(self, root):
        """Remove the rightmost node; return (remaining_tree, node_index)."""
        path = []
        node = root
        while self.right[node] >= 0:
            path.append(node)
            node = self.right[node]
        detached = node
        replacement = self.left[node]
        if path:
            self.right[path[-1]] = replacement
        else:
            root = replacement
        self.left[detached] = -1
        self.right[detached] = -1
        return root, detached

    # ------------------------------------------------------------- point query
    def at(self, t):
        """Use id covering point ``t`` (0 <= t < TIMELINE_MAX)."""
        node = self.root
        start, stop = self.start, self.stop
        while node >= 0:
            if t < start[node]:
                node = self.left[node]
            elif t >= stop[node]:
                node = self.right[node]
            else:
                return self.use[node]
        return 0

    # ------------------------------------------------------------ range assign
    def assign(self, lo, hi, use_id):
        """Assign use_id to every unit in the half-open range [lo, hi).

        Geometric rule, verified against a brute-force model: every existing
        run overlapping [lo, hi) keeps only
          * a prefix [s, lo) when s < lo,
          * a suffix [hi, e) when e > hi,
        with its old use; everything in between is overwritten by one new
        run [lo, hi), which then coalesces with same-use neighbours.

        Key splits produce L (starts < lo), M (starts in [lo, hi)) and R
        (starts >= hi).  A run that contains the whole range stays in L; a
        run starting exactly at hi stays in R.  Boundary nodes are removed
        with explicit pop helpers so node ownership is always unique.
        """
        L, rest = self.split(self.root, lo)   # L: starts < lo
        M, R = self.split(rest, hi)           # M: starts < hi, R: >= hi
        # so M holds starts in [lo, hi) and R holds starts >= hi

        # ---- left boundary run (covers lo), if any ------------------------
        left_geo = None
        left_node = -1
        if L >= 0:
            node = self._rightmost(L)
            if self.stop[node] > lo:
                left_geo = (self.start[node], self.stop[node],
                            self.use[node])
                L, left_node = self._pop_rightmost(L)

        spans_both = left_geo is not None and left_geo[1] > hi

        # ---- right boundary run (covers hi-1 and reaches past hi) ---------
        right_geo = None
        right_node = -1
        if not spans_both and M >= 0:
            node = self._rightmost(M)
            if self.stop[node] > hi:
                right_geo = (self.start[node], self.stop[node],
                             self.use[node])
                M, right_node = self._pop_rightmost(M)

        # Fully-covered middle runs are discarded.
        self._release_tree(M)

        # ---- build the middle, coalescing the left boundary ---------------
        mid_start = lo
        if left_geo is not None:
            ls, le, lu = left_geo
            if lu == use_id:
                middle = left_node           # reuse as middle seed
                mid_start = ls
            else:
                self.stop[left_node] = lo    # keep prefix in L
                L = self.merge(L, left_node)
                middle = self._alloc(lo, hi, use_id)
        else:
            middle = self._alloc(lo, hi, use_id)
            # coalesce a same-use run in L that ends exactly at lo
            if L >= 0:
                node = self._rightmost(L)
                if (self.stop[node] == lo
                        and self.use[node] == use_id):
                    L, head = self._pop_rightmost(L)
                    mid_start = self.start[head]
                    self.free.append(head)

        # ---- right boundary / suffix --------------------------------------
        mid_stop = hi
        if spans_both:
            ls, le, lu = left_geo
            if lu == use_id:
                mid_stop = le                # whole same-use run unchanged
            else:
                rn = self._alloc(hi, le, lu)
                R = self.merge(rn, R)
        elif right_geo is not None:
            rs, re_, ru = right_geo
            if ru == use_id:
                mid_stop = re_
                self.free.append(right_node)
            else:
                rn = self._alloc(hi, re_, ru)
                R = self.merge(rn, R)
                self.free.append(right_node)

        # A run starting exactly at hi with the same use is R's leftmost.
        if R >= 0:
            node = self._leftmost(R)
            if self.start[node] == hi and self.use[node] == use_id:
                R, head = self._pop_leftmost(R)
                mid_stop = self.stop[head]
                self.free.append(head)

        self.start[middle] = mid_start
        self.stop[middle] = mid_stop
        self.use[middle] = use_id

        self.root = self.merge(self.merge(L, middle), R)
        self._rebuild_if_needed()

    def _rebuild_if_needed(self):
        """Rebuild into compact arrays when the free-list watermark is high."""
        capacity = len(self.start)
        live = capacity - len(self.free)
        if capacity <= 8192 or capacity <= live * 2 + 4096:
            return
        fresh = IntervalTreap.from_runs(self.runs())
        self.start, self.stop, self.use = fresh.start, fresh.stop, fresh.use
        self.left, self.right, self.prio = (fresh.left, fresh.right,
                                            fresh.prio)
        self.root = fresh.root
        self.free = fresh.free
        self._rng = fresh._rng

    # ------------------------------------------------------------- traversals
    def runs(self):
        """Yield (start, stop, use_id) in timeline order."""
        start, stop, use, left, right = (self.start, self.stop, self.use,
                                         self.left, self.right)
        stack = []
        node = self.root
        while stack or node >= 0:
            while node >= 0:
                stack.append(node)
                node = left[node]
            node = stack.pop()
            yield start[node], stop[node], use[node]
            node = right[node]

    def summary(self, lo, hi):
        """Map use id -> (total length, earliest position) within [lo, hi)."""
        if lo >= hi:
            return {}
        start, stop, use, left, right = (self.start, self.stop, self.use,
                                         self.left, self.right)
        stack = []
        node = self.root
        out = {}
        while stack or node >= 0:
            while node >= 0:
                stack.append(node)
                node = left[node]
            node = stack.pop()
            s, e, u = start[node], stop[node], use[node]
            if s >= hi:
                break
            if e > lo:
                cs = s if s > lo else lo
                ce = e if e < hi else hi
                length = ce - cs
                cur = out.get(u)
                if cur is None:
                    out[u] = (length, cs)
                else:
                    out[u] = (cur[0] + length, cs if cs < cur[1] else cur[1])
            node = right[node]
        return out

    def node_count(self):
        return len(self.start) - len(self.free)

    # ------------------------------------------------------------- snapshot IO
    def to_runs_list(self):
        return list(self.runs())

    @classmethod
    def from_runs(cls, runs):
        """Build a treap in O(n) from ordered (start, stop, use) triples."""
        t = cls()
        prio = t.prio
        stack = []  # indices forming the right spine
        for (s, e, u) in runs:
            new = t._alloc(s, e, u)
            last = -1
            while stack and prio[stack[-1]] < prio[new]:
                last = stack.pop()
            t.left[new] = last
            if stack:
                t.right[stack[-1]] = new
            stack.append(new)
        t.root = stack[0] if stack else -1
        return t
