"""Audio operations shared by regression scenarios with a scripted controller."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import soundfile as sf

from speech_agent.configuration.loader import load_settings
from speech_agent.execution.worker import WorkerCall


def rendered_mix(service):
    return service.call('run_python', {'code': 'render_mix()'})['renders'][-1]


def review_candidate(service, criteria, *, sample_id=None, render_id=None, reference_sample_id=None,
                     judgment='accept', end_seconds=None):
    """Run one MOSS-Audio and Qwen listener round in a private worker, replacing the model endpoints."""
    if render_id is not None:
        path, _, _ = service.audio_sources.resolve(render_id=render_id)
        sample_id = service.project.import_asset(path).sample_id
    inputs = [sid for sid in dict.fromkeys([sample_id, reference_sample_id]) if sid is not None]
    config = load_settings(required_engines=())
    parent = SimpleNamespace(project=service.project, context=service.context,
                             config=config, tool_catalog=service.tool_catalog)
    worker = WorkerCall(parent, root_id='root', generation=1, agent_id='worker', call_id='review',
                        task=criteria or 'Describe the original', input_ids=inputs, constraints=[], acceptance_criteria=[])
    def respond(expert, *, candidate_path, reference_path, question, criteria, **connection):
        assert (reference_path is None) == (reference_sample_id is None)
        for sid, path in [(sample_id, candidate_path), (reference_sample_id, reference_path)]:
            if sid is None:
                continue
            expected = service.project.sample(sid)
            if end_seconds is None:
                assert Path(path).samefile(expected.file_path)
            else:
                audio, rate = sf.read(path, dtype='float32', always_2d=True)
                assert rate == expected.sample_rate
                np.testing.assert_array_equal(audio, expected.data[:round(end_seconds * rate)])
        if not criteria:
            return {'expert': expert, 'description': 'fixture description'}
        return {'expert': expert, 'judgment': judgment, 'evidence': 'fixture opinion'}
    try:
        qwen = dict(model='fixture-qwen', evaluation='fixture opinion',
                    acceptance=judgment if criteria else 'not_requested')
        with (patch('speech_agent.perception.expert_review.review_audio', respond),
              patch('speech_agent.perception.expert_review.qwen_review', return_value=qwen)):
            worker.review(sample_id=sample_id, reference_sample_id=reference_sample_id, end_seconds=end_seconds,
                          criteria=[criteria] if criteria else [], question='Does the audio meet the criterion?')
        reviews = worker.executor.context.state['reviews' if criteria else 'observations']
        assert [item['expert'] for item in reviews] == ['moss', 'qwen']
        return reviews
    finally:
        worker.executor.close()
