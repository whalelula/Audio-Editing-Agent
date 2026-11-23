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

    def _records(self) -> list[dict]:
        with self.lock:
            path = self.root / 'operations.jsonl'
            if not path.exists():
                return []
            with path.open(encoding='utf-8') as stream:
                return [json.loads(line) for line in stream]

    def all_for_sample(self, sample_id: str, *, tool=None, turn_id=None) -> list[dict]:
        """Keep every invocation even when several outputs share one audio ID."""
        return [r for r in self._records() if sample_id in r['outputs'].values()
                and (tool is None or r['tool'] == tool)
                and (turn_id is None or r.get('turn_id') == turn_id)]

    def all_for_input(self, sample_id: str, *, tool: str) -> list[dict]:
        return [r for r in self._records()
                if r['tool'] == tool and r.get('input_sample_id') == sample_id]

    def for_sample(self, sample_id: str, *, tool=None, turn_id=None) -> dict | None:
        """Resolve applicable lineage; never silently pick conflicting sources."""
        records = self.all_for_sample(sample_id, tool=tool, turn_id=turn_id)
        if not records:
            return None
        def binding(record):
            value = {k: record.get(k) for k in (
                'tool', 'operation', 'input_sample_id', 'reference_sample_id',
                'duration_context', 'alignment')}
            if record['tool'] == 'YuE2-match-crop-tool' and isinstance(value['alignment'], dict):
                # Playback lineage uses the source span. Search diagnostics,
                # including the per-invocation alignment file, can vary.
                alignment = value['alignment']
                value['alignment'] = {key: alignment.get(key) for key in (
                    'method', 'input_sample_id', 'reference_sample_id',
                    'start_frame', 'end_frame', 'sample_rate')}
            return value

        first = binding(records[0])
        if any(binding(r) != first for r in records[1:]):
            raise ValueError('Ambiguous operation lineage for ' + sample_id +
                             '; select an applicable tool and turn explicitly')
        return records[-1]
