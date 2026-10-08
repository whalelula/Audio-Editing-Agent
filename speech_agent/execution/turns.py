"""Per-request playback transactions over a persistent audio asset library."""
from __future__ import annotations

import copy
import json
import time

import soundfile as sf

from speech_agent.audio import Project
from speech_agent.audio.storage import new_id, write_json
from speech_agent.execution import TurnContext


class TurnTransaction:
    """Keep candidates; commit playback only after explicit task completion."""

    def __init__(self, project: Project, instruction: str):
        if not instruction.strip():
            raise ValueError('An editing instruction is required')
        self.project = project
        self.instruction = instruction
        self.id = new_id('turn')
        self.directory = project.root / 'turns' / self.id
        self.context = None
        self.before = None
        self.playlist_at_start = None

    def begin(self):
        project = self.project
        if TurnContext.index(project.root).get('active_turn'):
            raise ValueError('Recover or finish the active turn before starting another')
        self.before = project.snapshot()
        self.directory.mkdir(parents=True)
        write_json(self.directory / 'before.json', self.before)
        self.context = TurnContext.create(project.root, self.instruction, turn_id=self.id)
        self.context.update(status='running', started_at=time.time())
        # Publish recovery identity before expensive DSP or I/O.
        TurnContext.update_index(project.root, active_turn=self.id)
        self.context.save('turn_started', {'turn_id': self.id})
        playlist = project.playlist
        if playlist.clips or playlist.snapshot()['empty_duration'] > 0:
            baseline = self.directory / 'baseline.wav'
            audio = project.render()
            playlist.remember_empty_duration(len(audio) / playlist.sample_rate)
            sf.write(baseline, audio, playlist.sample_rate, subtype='FLOAT')
            asset = project.import_asset(baseline)
            self.context.update(baseline_sample_id=asset.sample_id)
        self.playlist_at_start = copy.deepcopy(project.state['playlist'])
        return self

    def finish(self, report: dict):
        if self.before is None or TurnContext.index(self.project.root).get('active_turn') != self.id:
            raise ValueError('This turn is not active')
        project = self.project
        candidate_path = self.directory / 'candidate.json'
        if candidate_path.exists():
            candidate = json.loads(candidate_path.read_text())
        else:
            candidate = project.snapshot()
            write_json(candidate_path, candidate)

        # Keep the first candidate and final decision across partial writes.
        # after.json is prepared before publishing that decision on context;
        # recovery can then replay the same audio state and outcome.
        after_path = self.directory / 'after.json'
        result = copy.deepcopy(self.context.state.get('finalization_report'))
        if result is None:
            committed = report.get('status') == 'completed'
            result = copy.deepcopy(report)
            result.update(turn_id=self.id, instruction=self.instruction, committed=committed)
            after = copy.deepcopy(candidate if committed else self.before)
            after['assets'].update(candidate['assets'])
            after['midi_assets'].update(candidate['midi_assets'])
            if committed and (result.get('output_path') or candidate['playlist'] != self.playlist_at_start):
                after['current_output_path'] = result.get('output_path')
            write_json(after_path, after)
            self.context.update(finalization_report=result, status=result['status'])
        else:
            after = json.loads(after_path.read_text())
        write_json(self.directory / 'report.json', result)
        if result['committed'] and project.state['playlist'] == after['playlist']:
            # Successful finalization keeps existing shared Playlist views live.
            after['playlist'] = project.state['playlist']
        project.state = after
        project.save('turn_committed' if result['committed'] else 'turn_rolled_back', {'turn_id': self.id})
        TurnContext.update_index(project.root, active_turn=None, last_turn_id=self.id,
                                 last_turn_report=str(self.directory / 'report.json'))
        return result


def recover_interrupted_turn(project: Project):
    """Recover playback on opening a crashed session; never rerun inference."""
    turn_id = TurnContext.index(project.root).get('active_turn')
    if not turn_id:
        return None
    TurnContext.validate_id(turn_id)
    directory = project.root / 'turns' / turn_id
    context = TurnContext.load(directory)
    transaction = TurnTransaction(project, context.instruction)
    transaction.id = turn_id
    transaction.directory = directory
    transaction.context = context
    transaction.before = json.loads((directory / 'before.json').read_text())
    return transaction.finish(dict(status='cancelled', output_path=None,
                                   error='Process ended before the turn was committed; playback restored'))
