"""Per-run logging: console + file through a background thread, plus structured metrics for progress checks.

Every CLI stage that touches a scene gets a run directory

    <scene>/logs/<cmd>_<YYYYmmdd-HHMMSS>/
        run.log        everything printed (plus Python warnings, which stay out of the console)
        metrics.jsonl  one JSON object per line: {"t", "event", ...}; events: start, chunk_start, step, chunk_end, end
        meta.json      argv, config, pid, host, status (running | done | failed | interrupted), times
    <scene>/logs/latest -> the newest run

Writes happen on a QueueListener thread, so the training loop only enqueues. Each line is flushed as it is written,
so `tail -f run.log` and `python -m splatting status <scene>` work while a run is going, also over ssh.

Metrics go through `Sink`s. JsonlSink is always on; another backend (wandb, tensorboard, ...) is one more Sink:

    class WandbSink(Sink):
        def __init__(self, run_dir, meta):  self.run = wandb.init(project=..., config=meta["config"], dir=run_dir)
        def log(self, rec):                 if rec["event"] == "step": self.run.log({f"chunk{rec['chunk']}/{k}": v ...})
        def close(self, status):            self.run.finish(exit_code=status != "done")

and is chosen with a `--sink wandb` flag that `RunLog` turns into that class.
"""

from __future__ import annotations

import json
import logging
import logging.handlers
import os
import queue
import socket
import sys
import time
import traceback
import warnings
from pathlib import Path

LOGS_DIR = "logs"


class Sink:
    """Destination for metric records. Called from the logging thread, never from the training loop."""

    def log(self, rec: dict) -> None: ...

    def close(self, status: str) -> None: ...


class JsonlSink(Sink):
    def __init__(self, path: Path):
        self.f = open(path, "a", buffering=1)

    def log(self, rec: dict) -> None:
        self.f.write(json.dumps(rec, separators=(",", ":")) + "\n")

    def close(self, status: str) -> None:
        self.f.close()


class _SinkHandler(logging.Handler):
    def __init__(self, sinks: list[Sink]):
        super().__init__()
        self.sinks = sinks

    def emit(self, record: logging.LogRecord) -> None:
        for s in self.sinks:
            try:
                s.log(record.msg)
            except Exception:   # a broken backend must not take the run down
                self.handleError(record)


class _Only(logging.Filter):
    def __init__(self, metrics: bool, warnings_ok: bool = True):
        super().__init__()
        self.metrics, self.warnings_ok = metrics, warnings_ok

    def filter(self, r: logging.LogRecord) -> bool:
        if r.name == "splatting.metrics":
            return self.metrics
        if self.metrics:
            return False
        return self.warnings_ok or r.name != "py.warnings"


class _FlushingFileHandler(logging.FileHandler):
    def emit(self, record):
        super().emit(record)
        self.flush()


class RunLog:
    """`with RunLog(scene.root, "train", argv, config) as rl:` then pass `rl` as `log=` and `rl.metric` as `metric=`."""

    def __init__(self, scene_root: Path, cmd: str, argv: list[str] | None = None, config: dict | None = None,
                 sinks: list[Sink] | None = None):
        stamp = time.strftime("%Y%m%d-%H%M%S")
        self.dir = Path(scene_root) / LOGS_DIR / f"{cmd}_{stamp}"
        self.dir.mkdir(parents=True, exist_ok=True)
        latest = self.dir.parent / "latest"
        try:
            if latest.is_symlink() or latest.exists():
                latest.unlink()
            latest.symlink_to(self.dir.name)
        except OSError:
            pass
        self.meta = {"cmd": cmd, "argv": argv if argv is not None else sys.argv, "config": config or {},
                     "pid": os.getpid(), "host": socket.gethostname(), "status": "running",
                     "started": time.strftime("%Y-%m-%dT%H:%M:%S"), "t0": time.time()}
        self._write_meta()
        self.sinks = [JsonlSink(self.dir / "metrics.jsonl"), *(sinks or [])]

        fmt = logging.Formatter("%(asctime)s %(message)s", "%H:%M:%S")
        console = logging.StreamHandler(sys.stdout)
        console.setFormatter(logging.Formatter("%(message)s"))
        console.addFilter(_Only(metrics=False, warnings_ok=False))
        file = _FlushingFileHandler(self.dir / "run.log")
        file.setFormatter(fmt)
        file.addFilter(_Only(metrics=False))
        sink = _SinkHandler(self.sinks)
        sink.addFilter(_Only(metrics=True))

        self._q: queue.Queue = queue.Queue(-1)
        self._handlers = (console, file, sink)
        self._listener = logging.handlers.QueueListener(self._q, *self._handlers, respect_handler_level=False)
        self._qh = logging.handlers.QueueHandler(self._q)
        # metric records keep their dict payload (QueueHandler.prepare would stringify msg)
        self._qh.prepare = lambda r: r  # type: ignore[method-assign]
        self.log = logging.getLogger("splatting")
        self.mlog = logging.getLogger("splatting.metrics")
        self._saved = None

    # ---- API used by the stages ----
    def __call__(self, msg: str) -> None:
        self.log.info(msg)

    def metric(self, event: str = "step", **kv) -> None:
        self.mlog.info({"t": round(time.time(), 3), "event": event, **kv})

    # ---- lifecycle ----
    def __enter__(self) -> "RunLog":
        root = logging.getLogger()
        self._saved = (root.handlers[:], root.level, self.log.propagate)
        root.handlers[:] = [self._qh]
        root.setLevel(logging.INFO)
        logging.captureWarnings(True)
        warnings.simplefilter("default")
        self._listener.start()
        self(f"run log: {self.dir}")
        self.metric("start", cmd=self.meta["cmd"], config=self.meta["config"])
        return self

    def __exit__(self, et, ev, tb) -> bool:
        if et is None:
            status = "done"
        elif issubclass(et, KeyboardInterrupt):
            status = "interrupted"
        else:
            status = "failed"
            self.log.error("".join(traceback.format_exception(et, ev, tb)).rstrip())
        self.metric("end", status=status, seconds=round(time.time() - self.meta["t0"], 1))
        self._listener.stop()                     # drains the queue
        for h in self._handlers:
            h.close()
        for s in self.sinks:
            try:
                s.close(status)
            except Exception:
                pass
        root = logging.getLogger()
        root.handlers[:], lvl, _ = self._saved
        root.setLevel(lvl)
        logging.captureWarnings(False)
        self.meta.update(status=status, ended=time.strftime("%Y-%m-%dT%H:%M:%S"),
                         seconds=round(time.time() - self.meta["t0"], 1))
        self._write_meta()
        return False                              # re-raise; the traceback is in run.log already

    def _write_meta(self):
        tmp = self.dir / "meta.json.tmp"
        tmp.write_text(json.dumps(self.meta, indent=1, default=str))
        tmp.replace(self.dir / "meta.json")


# ---------------- reading runs back (status command) ----------------
def find_run(scene_root: Path, run: str | None = None) -> Path:
    logs = Path(scene_root) / LOGS_DIR
    if run:
        p = Path(run)
        return p if p.is_dir() else logs / run
    if (logs / "latest").exists():
        return (logs / "latest").resolve()
    runs = sorted(p for p in logs.iterdir() if p.is_dir()) if logs.is_dir() else []
    if not runs:
        raise FileNotFoundError(f"no runs under {logs}")
    return runs[-1]


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _fmt_s(s: float) -> str:
    s = int(max(s, 0))
    return f"{s // 3600}h{s // 60 % 60:02d}m" if s >= 3600 else f"{s // 60}m{s % 60:02d}s"


def status(run_dir: Path, tail: int = 5) -> str:
    meta = json.loads((run_dir / "meta.json").read_text())
    recs = []
    mp = run_dir / "metrics.jsonl"
    if mp.is_file():
        for line in mp.read_text().splitlines():
            try:
                recs.append(json.loads(line))
            except json.JSONDecodeError:
                pass                                # a line being written right now
    st = meta["status"]
    if st == "running" and meta.get("host") == socket.gethostname() and not _alive(meta["pid"]):
        st = "died (process gone without an end record)"
    now = time.time()
    last_t = recs[-1]["t"] if recs else meta["t0"]
    out = [f"{run_dir}", f"  {meta['cmd']}  status: {st}  pid {meta['pid']}@{meta['host']}  "
           f"started {meta['started']}  elapsed {_fmt_s((meta.get('seconds') or now - meta['t0']))}  "
           f"last record {_fmt_s(now - last_t)} ago"]
    starts = [r for r in recs if r["event"] == "chunk_start"]
    ends = {r["chunk"]: r for r in recs if r["event"] == "chunk_end"}
    steps = [r for r in recs if r["event"] == "step"]
    if starts:
        total = starts[-1].get("of", len(starts))
        done = [ends[c] for c in ends]
        out.append(f"  chunks: {len(done)}/{total} done")
        for r in done:
            extra = "".join(f"  {k} {r[k]:,}" if isinstance(r[k], int) else f"  {k} {r[k]:.2f}"
                            for k in ("n", "psnr") if k in r)
            out.append(f"    chunk {r['chunk']}: {_fmt_s(r['seconds'])}{extra}")
        cur = starts[-1]
        cur_steps = [s for s in steps if s["chunk"] == cur["chunk"]]
        if cur["chunk"] not in ends and cur_steps:
            s = cur_steps[-1]
            frac = s["step"] / s["iters"]
            el = s["t"] - cur["t"]
            chunk_eta = el / max(frac, 1e-6) - el
            per_chunk = (sum(r["seconds"] for r in done) / len(done)) if done else el / max(frac, 1e-6)
            left = total - len(done) - 1
            bar = "#" * int(30 * frac) + "." * (30 - int(30 * frac))
            vals = "  ".join(f"{k} {s[k]:,}" if isinstance(s[k], int) else f"{k} {s[k]:.4g}"
                             for k in ("loss", "psnr", "depth", "n", "it_s", "peak_gb") if k in s)
            out.append(f"  chunk {cur['chunk']} [{bar}] {s['step']}/{s['iters']}  {vals}")
            if st == "running":
                out.append(f"  ETA: chunk {_fmt_s(chunk_eta)}, run ~{_fmt_s(chunk_eta + left * per_chunk)} "
                           f"({left} more chunk(s) at ~{_fmt_s(per_chunk)})")
    if tail:
        lines = (run_dir / "run.log").read_text().splitlines() if (run_dir / "run.log").is_file() else []
        out.append("  --- run.log tail ---")
        out.extend("  " + ln for ln in lines[-tail:])
    return "\n".join(out)
