"""Reject PE checkpoints that the pinned official SAM loader cannot read."""
import json

import pytest

from speech_agent.models.sam.checks import asset_checks


def span_files(path, config):
    (path / 'config.json').write_text(config)
    for name in ('model.safetensors', 'tokenizer.json', 'tokenizer_config.json',
                 'preprocessor_config.json'):
        (path / name).write_text('{}')


def span_checks(path):
    return [check for check in asset_checks({'span_checkpoint': str(path)})
            if check['name'].startswith('sam.span_checkpoint')]


@pytest.mark.parametrize('config', [
    json.dumps({'model_type': 'pe_audio', 'audio_config': {'hidden_size': 1792},
                'text_config': {'num_hidden_layers': 22}}),
    '[]',
    '{invalid json',
])
def test_span_rejects_wrong_or_invalid_config_before_model_loading(tmp_path, config):
    span_files(tmp_path, config)
    checks = span_checks(tmp_path)
    assert any(not check['ok'] and 'perception_models' in check['detail']
               for check in checks)


def test_span_accepts_official_perception_models_layout(tmp_path):
    span_files(tmp_path, json.dumps({
        'audio_model': {'audio_transformer': {'hidden_size': 1792}},
        'text_model': {'model_type': 'modernbert', 'num_hidden_layers': 28},
        'output_dim': 1024, 'nth_text_layer': 22,
    }))
    assert all(check['ok'] for check in span_checks(tmp_path))


def test_span_requires_the_exact_file_loaded_by_official_code(tmp_path):
    (tmp_path / 'config.json').write_text(json.dumps({
        'audio_model': {'audio_transformer': {}}, 'text_model': {'model_type': 'modernbert'},
    }))
    for name in ('pytorch_model.bin', 'tokenizer.json', 'tokenizer_config.json',
                 'preprocessor_config.json'):
        (tmp_path / name).write_text('{}')
    assert any(not check['ok'] and 'model.safetensors' in check['detail']
               for check in span_checks(tmp_path))
