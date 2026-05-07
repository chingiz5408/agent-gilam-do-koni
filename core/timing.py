import time

_session_min = {}  # har bir bosqich uchun sessiya minimumi


def _fmt(seconds):
    return f"{seconds * 1000:.1f}ms"


class QueryTimer:
    def __init__(self):
        self._marks = {}
        self._start = None

    def start(self):
        self._start = time.perf_counter()
        self._marks = {}

    def mark(self, label):
        self._marks[label] = time.perf_counter()

    def report(self):
        if self._start is None:
            return

        total = time.perf_counter() - self._start
        phases = {}

        prev = self._start
        for label, t in self._marks.items():
            phases[label] = t - prev
            prev = t

        for label, dur in phases.items():
            if label not in _session_min or dur < _session_min[label]:
                _session_min[label] = dur
        if "total" not in _session_min or total < _session_min["total"]:
            _session_min["total"] = total

        print("\n⏱️  Vaqt:")
        for label, dur in phases.items():
            min_dur = _session_min[label]
            marker = " ← min" if dur == min_dur else f" (min: {_fmt(min_dur)})"
            print(f"   {label:<20} {_fmt(dur)}{marker}")
        min_total = _session_min["total"]
        marker = " ← min" if total == min_total else f" (min: {_fmt(min_total)})"
        print(f"   {'JAMI':<20} {_fmt(total)}{marker}")
