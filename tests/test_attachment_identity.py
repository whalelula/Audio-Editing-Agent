"""Numbered attachments survive the native router, worker and model tool boundaries."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from native_fixture import native
from speech_agent.audio import Project
from speech_agent.interfaces.cli import _run_prepared_task
from speech_agent.models.moss_transcribe.runtime import MODEL_NAME, parse_segments
from test_loop_sessions import tool_results
from test_service import Engines, service


@pytest.mark.parametrize('content,voice', [('audio2', 'audio1'), ('audio1', 'audio2')])
def test_numbered_attachments_in_native_delegation(tmp_path, native, monkeypatch, content, voice):
    frames = {'audio1': 9824, 'audio2': 42720}  # 1.228 and 5.340 seconds at 8 kHz
    words = {'audio1': 'Short phrase.', 'audio2': 'First sentence. Okay. Last sentence.'}
    paths = {label: tmp_path / f'clip-{i}.wav' for i, label in enumerate(frames)}
    for i, label in enumerate(frames):
        sf.write(paths[label], np.full(frames[label], (i + 1) / 8), 8000, subtype='FLOAT')

    # The native loop, HTTP dispatch, project import and tool executor are real.
    # Stand in for the speech models at the boundary where they receive the audio.
    transcribed, generated = [], []
    engines = Engines()

    def transcribe(path, output_dir):
        transcribed.append(Path(path).read_bytes())
        duration = sf.info(path).duration
        label = next(label for label, n in frames.items() if n == sf.info(path).frames)
        raw = f'[0][S01]{words[label]}[{duration}]'
        return dict(model=MODEL_NAME, raw_text=raw, audio_seconds=duration, segments=parse_segments(raw, duration))

    def generate(path, instruction, output_dir, **kwargs):
        generated.append((Path(path).read_bytes(), instruction, kwargs['transcript']))
        return dict(edited_path=path, metadata={})

    monkeypatch.setattr(engines, 'moss_transcribe', transcribe, raising=False)
    monkeypatch.setattr(engines, 'edit', generate)
    monkeypatch.setattr('speech_agent.models.EngineManager', lambda cfg: engines)
    native.config['model_services']['enabled'] = ['moss_transcribe', 'auk']
    native.config['plugins']['generation']['enabled'] = True
    root_map, worker_map = {}, {}
    instruction = (f'Replace the timbre of the female voice in {content} with that of {voice}, '
                   f'while keeping the content of {content} unchanged.')

    def decide(request):
        user = [m['content'] for m in request['messages'] if m['role'] == 'user']
        results = tool_results(request)
        if any(t['function']['name'] == 'delegate_audio_edit' for t in request['tools']):
            if not results:
                facts = json.loads(next(text for text in user if text.startswith('{')).splitlines()[0])
                assert facts['instruction'] == instruction
                root_map.update(facts.get('attachment_sample_ids', {}))
                if content not in root_map or voice not in root_map:
                    return 'Missing numbered inputs.'
                return 'delegate_audio_edit', {'task': instruction, 'input_ids': [root_map[content], root_map[voice]]}
            if len(results) == 1:
                return 'workflow_finish', {'summary': results[0]['conclusion']}
            return 'Done.'
        if not results:
            transcript = next(t['function'] for t in request['tools'] if t['function']['name'] == 'moss_transcribe')
            assert set(transcript['parameters']['properties']) == {'arguments'}
            for line in user[-1].splitlines():
                if line.startswith('attachment_sample_ids'):
                    worker_map.update(json.loads(line.split(':', 1)[1]))
            if content not in worker_map or voice not in worker_map:
                return 'Missing delegated attachment identities.'
            return 'moss_transcribe', {'arguments': {'sample_id': worker_map[content]}}
        if len(results) == 1:
            return 'moss_transcribe', {'arguments': {'sample_id': worker_map[voice]}}
        if len(results) == 2:
            return 'AuK-generate-tool', {'arguments': {
                'reference_sample_id': worker_map[voice], 'instruction': results[0]['segments'][0]['text']}}
        return 'deliver_worker_audio', {'sample_ids': [results[-1]['sample_id']], 'summary': 'Candidate produced.'}

    native.script[:] = [decide]
    output = tmp_path / 'result'
    args = SimpleNamespace(audio=paths['audio1'], reference_audio=paths['audio2'], instruction=instruction,
                           output_dir=output)
    status = _run_prepared_task(args, native.config)
    state = Project(output).state
    assert root_map == worker_map == {'audio1': state['original_sample_id'], 'audio2': state['reference_sample_id']}
    assert transcribed == [paths[content].read_bytes(), paths[voice].read_bytes()]
    assert generated == [(paths[voice].read_bytes(), words[content], words[voice])]
    assert status == 0


def test_delegating_only_audio2_preserves_its_number(tmp_path):
    from speech_agent.configuration.loader import load_settings
    from speech_agent.execution.context import TurnContext
    from speech_agent.execution.tools import ToolExecutor
    from speech_agent.execution.worker import WorkerCall

    first, second = tmp_path / 'first.wav', tmp_path / 'second.wav'
    sf.write(first, np.full(8, .125), 8000)
    sf.write(second, np.full(16, .25), 8000)
    project = Project.create(tmp_path / 'root', first, reference_audio=second)
    config = load_settings(required_engines=())
    task = 'Inspect audio2.'
    parent = ToolExecutor(project, config, context=TurnContext.create(project.root, task))
    audio2 = project.state['reference_sample_id']
    call = WorkerCall(parent, root_id='r', generation=1, agent_id='w', call_id='c',
                      task=task, input_ids=[audio2], constraints=[], acceptance_criteria=[])
    private = Project(call.executor.project.root)
    assert private.attachment_sample_ids == call.executor.context.state['attachment_sample_ids'] == {'audio2': audio2}
    assert Path(private.sample(audio2).file_path).read_bytes() == second.read_bytes()
