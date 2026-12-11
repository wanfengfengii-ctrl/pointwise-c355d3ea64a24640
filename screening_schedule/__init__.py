"""screening_schedule: durable integer-timeline reservation book.

Public contract::

    from screening_schedule import open
    book = open(path)                 # read-write handle on the current book
    book = open(path, revision=7)     # read-only handle on a retained revision

See ``store`` for the on-disk format and the crash-recovery rules.
"""

from .store import open_schedule as open, TIMELINE_MAX

__all__ = ["open", "TIMELINE_MAX"]
__version__ = "1.0.0"
