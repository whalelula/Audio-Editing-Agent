"""Append-only asset processing evidence, separate from audio state snapshots."""
import json
import os
from pathlib import Path
import threading

class OperationLog:
    def __init__(self, project_root, *, lock=None):
        self.root = Path(project_root)
        self.lock = lock or threading.RLock()

    def record(self, tool: str, operation: str, outputs: dict[str, str], **details) -> None:
        """One completed model or DSP operation, outside snapshots and tool context."""
        record = dict(tool=tool, operation=operation, outputs=outputs,
                      **{k: v for k, v in details.items() if v is not None})
        line = json.dumps(record, ensure_ascii=False, allow_nan=False) + '\n'
        with self.lock, (self.root / 'operations.jsonl').open('a', encoding='utf-8') as stream:
            stream.write(line)
            stream.flush()
            os.fsync(stream.fileno())

    def for_sample(self, sample_id: str) -> dict | None:
        """Find a processed asset's origin; plain imported assets have no operation."""
        if not (self.root / 'operations.jsonl').exists():
            return None
        with self.lock, (self.root / 'operations.jsonl').open(encoding='utf-8') as stream:
            for line in stream:
                record = json.loads(line)
                if sample_id in record['outputs'].values():
                    return record
        return None
