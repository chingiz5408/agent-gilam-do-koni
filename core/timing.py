import time
import logging

logger = logging.getLogger(__name__)


class QueryTimer:
    def __init__(self, name="request"):
        self.name = name
        self._marks = {}
        self._start = None
        self._prev = None

    def start(self):
        self._start = time.perf_counter()
        self._prev = self._start
        self._marks = {}

    def mark(self, label):
        now = time.perf_counter()
        dur = now - self._prev
        self._marks[label] = {"time": now, "since_prev_ms": dur * 1000}
        self._prev = now

    def log(self, extra=""):
        if self._start is None:
            return
        now = time.perf_counter()
        total_ms = (now - self._start) * 1000
        parts = []
        cum = self._start
        for label, m in self._marks.items():
            phase_ms = m["since_prev_ms"]
            cum_pct = ((m["time"] - self._start) / (now - self._start)) * 100 if (now - self._start) > 0 else 0
            parts.append(f"{label}={phase_ms:.0f}ms")
            cum = m["time"]
        joined = " | ".join(parts)
        msg = f"[TIMING] [{self.name}] total={total_ms:.0f}ms {joined}"
        if extra:
            msg += f" {extra}"
        logger.info(msg)
