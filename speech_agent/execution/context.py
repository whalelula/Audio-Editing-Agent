"""Durable execution state for one turn; audio projects contain no run state."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import threading
import time

from ..audio.storage import new_id, write_json


class TurnContext:
    def __init__(self, directory: Path, state: dict):
        self.directory = Path(directory)
        self.state = state
        self.lock = threading.RLock()

    @classmethod
    def create(cls, project_root, instruction: str, *, turn_id=None):
        turn_id = turn_id or new_id('turn')
        cls.validate_id(turn_id)
        directory = Path(project_root).resolve() / 'turns' / turn_id
        context = cls(directory, dict(turn_id=turn_id, instruction=instruction,
            created_at=time.time(),
            output_dir=str(directory), engine_attempts={},
            reviews=[], renders=[], observations=[], transcripts={}, status='pending', tool_calls=0))
        context.save()
        return context

    @classmethod
    def load(cls, directory):
        directory = Path(directory)
        state = json.loads((directory / 'context.json').read_text())
        cls.validate_id(state['turn_id'])
        if state['turn_id'] != directory.name:
            raise ValueError('Turn context identity does not match directory')
        return cls(directory, state)

    @staticmethod
    def validate_id(turn_id):
        if not isinstance(turn_id, str) or not turn_id.startswith('turn_') or Path(turn_id).name != turn_id:
            raise ValueError('Invalid active turn ID')

    @staticmethod
    def index(project_root):
        path = Path(project_root) / 'turns' / 'index.json'
        return json.loads(path.read_text()) if path.exists() else {}

    @classmethod
    def latest(cls, project_root):
        index = cls.index(project_root)
        turn_id = index.get('active_turn') or index.get('last_turn_id')
        if turn_id is None:
            return None
        cls.validate_id(turn_id)
        return cls.load(Path(project_root) / 'turns' / turn_id)

    @staticmethod
    def update_index(project_root, **fields):
        state = TurnContext.index(project_root)
        state.update(fields)
        write_json(Path(project_root) / 'turns' / 'index.json', state)

    @property
    def id(self):
        return self.state['turn_id']

    @property
    def instruction(self):
        return self.state['instruction']

    @property
    def output_directory(self):
        return Path(self.state['output_dir'])

    def save(self, action=None, details=None):
        with self.lock:
            write_json(self.directory / 'context.json', self.state)
            if action:
                write_json(self.directory / 'events' / f'{time.time_ns()}_{new_id("e")}.json',
                           dict(time=time.time(), action=action, details=details or {}))

    def update(self, **fields):
        with self.lock:
            self.state.update(fields)
            self.save()

    def consume_tool_call(self, maximum):
        with self.lock:
            if maximum is not None and maximum >= 0 and self.state['tool_calls'] >= maximum:
                raise ValueError('Task tool-call budget exhausted')
            self.state['tool_calls'] += 1
            self.save()

    def consume_engine_call(self, engine, sample_id, maximum):
        with self.lock:
            attempts = self.state['engine_attempts']
            if maximum is not None and maximum >= 0 and sum(attempts.values()) >= maximum:
                raise ValueError('Engine call budget exhausted')
            key = f'{engine}:{sample_id or "generation"}'
            attempts[key] = attempts.get(key, 0) + 1
            self.save('engine_attempt', dict(engine=engine, sample_id=sample_id, attempt=attempts[key]))
            return attempts[key]

    def cache_transcript(self, key, record):
        with self.lock:
            self.state['transcripts'][key] = copy.deepcopy(record)
            self.save('transcribed', record)

    def record_observation(self, record):
        with self.lock:
            self.state['observations'].append(copy.deepcopy(record))
            self.save('listened', record)

    def record_review(self, record):
        with self.lock:
            self.state['reviews'].append(copy.deepcopy(record))
            self.save('reviewed', record)

    def available_observations(self):
        """Registered evidence across durable turns, with active in-memory state authoritative."""
        records = {}
        history = []
        for path in self.directory.parent.glob('turn_*/context.json'):
            if path.parent == self.directory or not path.resolve().is_relative_to(self.directory.parent.resolve()):
                continue
            state = json.loads(path.read_text())
            timestamp = state.get('created_at', state.get('started_at'))
            if timestamp is None:
                # Earlier pending contexts may have neither timestamp. Use
                # durable event times; undated evidence precedes dated turns.
                events = [json.loads(event.read_text())['time'] for event in path.parent.glob('events/*.json')]
                timestamp = min(events) if events else 0
            history.append((timestamp, state))
        for _, state in sorted(history, key=lambda item: item[0]):
            for record in state.get('observations', []):
                records.pop(record['observation_id'], None)
                records[record['observation_id']] = copy.deepcopy(record)
        for record in self.state['observations']:
            records.pop(record['observation_id'], None)
            records[record['observation_id']] = copy.deepcopy(record)
        return list(records.values())

    def record_render(self, record):
        with self.lock:
            self.state['renders'].append(copy.deepcopy(record))
            self.save('rendered', record)
