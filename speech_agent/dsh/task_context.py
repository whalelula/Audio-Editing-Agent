"""Task facts and configuration for the native dsh skill invocation boundary."""
from __future__ import annotations

import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[2]


def skill_options(config):
    settings = config.get('skills', {})
    name = settings.get('core', 'audio')
    if not isinstance(name, str) or not re.fullmatch(r'[a-z0-9]+(?:-[a-z0-9]+)*', name):
        raise ValueError('skills.core must be a valid dsh skill name, e.g. audio')
    directories = settings.get('directories', [str(ROOT/'skills')])
    if (not isinstance(directories, list) or not directories or
            any(not isinstance(path, str) or not Path(path).is_dir() for path in directories)):
        raise ValueError('skills.directories must list existing skill directories')
    return name, [str(Path(path).resolve()) for path in directories]


def skill_task(task, config):
    """An explicit native invocation; the skill body is loaded by dsh itself."""
    name, _ = skill_options(config)
    return f'/{name}\n{task}'


def task_facts(project, context, *, previous_turn=None):
    from speech_agent.execution.evidence import concise_observation
    run = context.state
    return json.dumps({
        'instruction': context.instruction,
        'turn_id': run.get('turn_id'),
        'baseline_sample_id': run.get('baseline_sample_id') if run.get('turn_id') else project.original_sample_id,
        'original_sample_id': project.original_sample_id,
        'reference_sample_id': project.state.get('reference_sample_id'),
        'playlist': project.state['playlist'],
        'previous_turn': previous_turn,
        'available_observations': [concise_observation(record) for record in context.available_observations()[-30:]],
        'midi_assets': [dict(midi_id=record['midi_id'], observed=record['observed'], summary=record['summary'])
                        for record in list(project.state.get('midi_assets', {}).values())[-30:]],
    }, ensure_ascii=False)
