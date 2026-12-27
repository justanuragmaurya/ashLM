"""A run's own record, as plain files we own. W&B (if enabled) is just a live mirror of it.

    <run_dir>/config.json     every setting and derived number (rewritten at each start/resume)
    <run_dir>/metrics.jsonl   one JSON object per line: every training step, eval, sample, checkpoint
    <run_dir>/train.log       the human-readable log, exactly as printed

Every metrics line has "kind" ("train", "val", "sample", "checkpoint", "start", "end"), "step",
and "time" (Unix seconds). Lines are flushed as they're written, so a crash loses nothing logged
before it. After a resume, steps between the last checkpoint and the crash appear twice; readers
keep the LAST line for each (kind, step), which is what actually led to the final model.

Only the main process writes; on other ranks every method does nothing.
"""

import json
import os
import time

from ashlm.common import is_main_process, mirror_print0_to


class RunLog:
    def __init__(self, run_dir: str, wandb_run=None):
        self.enabled = is_main_process()
        self.wandb = wandb_run
        self.run_dir = run_dir
        self._metrics = None
        if self.enabled:
            os.makedirs(run_dir, exist_ok=True)
            self._metrics = open(os.path.join(run_dir, "metrics.jsonl"), "a", buffering=1)  # line-buffered
            mirror_print0_to(os.path.join(run_dir, "train.log"))

    def write_config(self, config: dict) -> None:
        if self.enabled:
            path = os.path.join(self.run_dir, "config.json")
            with open(path + ".tmp", "w") as f:
                json.dump(config, f, indent=2, default=str)
            os.replace(path + ".tmp", path)

    def log(self, kind: str, step: int, **values) -> None:
        if not self.enabled:
            return
        record = {"kind": kind, "step": step, "time": round(time.time(), 3), **values}
        self._metrics.write(json.dumps(record, default=str) + "\n")
        if self.wandb is not None and kind in ("train", "val"):
            numbers = {f"{kind}/{k}": v for k, v in values.items() if isinstance(v, (int, float))}
            self.wandb.log(numbers, step=step)

    def close(self) -> None:
        if self._metrics is not None:
            self._metrics.close()
            self._metrics = None
        mirror_print0_to(None)


def read_metrics(path: str) -> list[dict]:
    """All records, keeping only the last one for each (kind, step); see the module docstring."""
    latest = {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:  # a line cut off by a crash
                continue
            kind = record["kind"]
            if kind == "sample":  # several prompts per step
                key = (kind, record["step"], record.get("prompt"))
            elif kind in ("start", "end"):  # one per session: keep them all
                key = (kind, record["step"], record["time"])
            else:  # train, val, checkpoint: the last one for a step wins
                key = (kind, record["step"])
            latest[key] = record
    return sorted(latest.values(), key=lambda r: (r["step"], r["time"]))
