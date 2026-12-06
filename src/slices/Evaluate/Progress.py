# Terminal logging for the corpus evaluation (infra for this slice only).
#
# Only the parent process prints: decode workers return results and stay silent, so every line is
# whole, in order, and timestamped by the project's loguru format (warnings stand out in colour).
# A corpus decode is otherwise a long silent grind: the first result proves the pipeline is live,
# then ~20 evenly spaced ticks carry elapsed/ETA plus whatever running metric the caller passes --
# seeing WER drift on tick 3 beats discovering it an hour later.
import time

from src.shared_kernel.Logging_Adapter import configure_logging

log = configure_logging()


def hms(seconds: float) -> str:
    s = int(seconds)
    return f"{s // 3600:d}h{s % 3600 // 60:02d}m" if s >= 3600 else f"{s // 60:d}m{s % 60:02d}s"


class Progress:
    def __init__(self, tag: str, total: int, ticks: int = 20) -> None:
        self.tag = tag
        self.total = total
        self.every = max(1, total // max(1, ticks))
        self.start = time.perf_counter()
        # Results arrive a shard at a time, so `done` jumps: a tick fires when it enters a new
        # bucket of `every` utterances, not when it lands exactly on a multiple.
        self._bucket = -1

    @property
    def elapsed(self) -> float:
        return time.perf_counter() - self.start

    def tick(self, done: int, extra: str = "") -> None:
        bucket = done // self.every
        if done >= self.total or (self._bucket >= 0 and bucket <= self._bucket):
            return
        self._bucket = bucket
        el = self.elapsed
        per = el / max(1, done)
        log.info(
            f"{self.tag:<10}{done:>6}/{self.total:<6}{100 * done / max(1, self.total):>4.0f}%"
            f"  {hms(el)} elapsed  ETA {hms(per * (self.total - done))}  {per:.3f}s/utt"
            + (f"  │ {extra}" if extra else "")
        )

    def done(self, extra: str = "") -> None:
        log.info(
            f"{self.tag:<10}{self.total:>6} utts done in {hms(self.elapsed)}"
            + (f"  │ {extra}" if extra else "")
        )
