"""Project bundle reaches the native agent; the external LLM is scripted here.

These tests prove loading/authority/recovery, not the model's editing judgment.
Real judgment and audio acceptance are recorded separately.
"""
import json
from pathlib import Path

from speech_agent.dsh.profile import run_dsh
from speech_agent.dsh.conversation import Conversation
from test_native_task_context import native
from test_native_subagents import is_worker
from test_service import service

CORE = 'using-sound-editing-superpowers'
SPECIALISTS = ('analyzing-audio', 'planning-sound-edits', 'preparing-audio-assets',
               'arranging-audio-clips', 'reviewing-audio', 'correcting-sound-edits',
               'finishing-sound-editing', 'selecting-audio-models', 'working-with-speech',
               'working-with-sound-effects', 'working-with-music')
BUNDLE = Path(__file__).parents[1] / 'skills/sound_editing_superpowers'


def body(name):
    return (BUNDLE/name/'SKILL.md').read_text().split('---', 2)[2].strip()


def messages(request):
    return '\n'.join(str(message.get('content', '')) for message in request['messages'])


def test_default_bundle_is_discovered_and_specialists_load_on_demand(native):
    native.script[:] = [[('skill', {'name': name}) for name in SPECIALISTS], 'Loaded.']
    result = run_dsh('Inspect the available speech skills.', native.workspace, native.endpoint,
                     'fixture-token', native.config)
    assert result.returncode == 0, result.stderr + result.stdout
    first, last = map(messages, (native.requests[0], native.requests[-1]))
    assert all(name in first for name in (CORE, *SPECIALISTS))
    assert body(CORE) in first
    for name in SPECIALISTS:
        assert body(name) not in first
        assert body(name) in last


def test_worker_can_load_review_skill_with_bounded_authority(native):
    worker_requests = []
    def respond(request):
        if is_worker(request):
            worker_requests.append(request)
            if len(worker_requests) == 1:
                return ('skill', {'name': 'reviewing-audio'})
            return 'Review evidence is unavailable; no quality verdict.'
        if any(m['role'] == 'tool' for m in request['messages']):
            return 'Collected the bounded review.'
        return ('subagent', {'description': 'Review candidate',
                             'prompt': 'Review candidate S2; return findings without adopting it.'})
    native.script[:] = [respond]
    result = run_dsh('Delegate a review.', native.workspace, native.endpoint, 'fixture-token', native.config)
    assert result.returncode == 0, result.stderr + result.stdout
    assert len(worker_requests) == 2
    assert body('reviewing-audio') in messages(worker_requests[-1])
    tools = {tool['function']['name'] for tool in worker_requests[-1]['tools']}
    assert 'skill' in tools
    assert not tools & {'playing_update', 'playing_replace', 'mixing_render', 'workflow_finish'}


def test_compaction_keeps_core_and_allows_specialist_reload(native, monkeypatch):
    native.config['dsh']['compaction'] = {'threshold_ratio': .02, 'retain_ratio': .001,
                                        'headroom_tokens': 8192, 'max_tokens': 8192}
    original = native.service.call
    def call(name, args):
        if name == 'playing_inspect':
            return {'details': 'Old project observation. ' * 16000}
        return original(name, args)
    monkeypatch.setattr(native.service, 'call', call)
    ordinary, summaries = [], []
    def respond(request):
        if 'You are now acting as a compaction engine' in json.dumps(request):
            summaries.append(request)
            return 'Current task remains open. Reload the review method before assessing new evidence.'
        ordinary.append(request)
        if len(ordinary) in (1, 3):
            return ('skill', {'name': 'selecting-audio-models'})
        if len(ordinary) == 2:
            return ('playing_inspect', {})
        return 'Review method reloaded.'
    native.script[:] = [respond]
    with Conversation(native.config, native.workspace, 'sound-skill-recovery', native.endpoint,
                      'fixture-token') as conversation:
        result = conversation.run('TASK_BOUNDARY: preserve the original words.')
    assert result['returncode'] == 0
    assert summaries
    assert body(CORE) in messages(ordinary[-1])
    assert body('selecting-audio-models') in messages(ordinary[-1])
    assert 'TASK_BOUNDARY' in messages(ordinary[-1])
