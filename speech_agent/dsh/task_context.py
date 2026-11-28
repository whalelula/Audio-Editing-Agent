"""Project facts supplied to the router for the current editing turn."""
from __future__ import annotations

import json


def task_facts(project, context, *, previous_turn=None):
    from speech_agent.execution.evidence import concise_observation
    run = context.state
    return json.dumps({
        'instruction': context.instruction,
        'turn_id': run.get('turn_id'),
        'attachment_sample_ids': project.attachment_sample_ids,
        'original_sample_id': project.original_sample_id,
        'reference_sample_id': project.state.get('reference_sample_id'),
        'playlist': project.state['playlist'],
        'previous_turn': previous_turn,
        'available_observations': [concise_observation(record) for record in context.available_observations()[-30:]],
        'midi_assets': [dict(midi_id=record['midi_id'], observed=record['observed'], summary=record['summary'])
                        for record in list(project.state.get('midi_assets', {}).values())[-30:]],
    }, ensure_ascii=False)
