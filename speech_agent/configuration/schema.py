"""Project-owned configuration keys and basic types (standard library only)."""
from __future__ import annotations

import math

from speech_agent.execution.catalogue import TOOLS, role_tool_names, validate_plugin_settings
from speech_agent.perception.config import MOSS_GENERATION_FIELDS, REMOTE_FIELDS, validate_moss_generation

FIELDS = {
    'deepseek': {'base_url', 'model', 'api_key_env', 'api_key_file', 'timeout'},
    'qwen': {'provider', 'window_seconds', 'max_inline_bytes', 'total_timeout_seconds',
             'worker_log', 'remote'},
    'qwen.remote': REMOTE_FIELDS,
    'loop': {'max_steps', 'experts', 'router_tools', 'worker_tools',
             'staged_planning', 'worker_python_loop', 'delivery_gate', 'require_moss_for_auk', 'pass_original_request', 'require_listen_before_edit', 'grounding_skills', 'readonly_inspect_worker', 'transcript_boundary_guard', 'moss_tolerant_parse', 'sam_expose_spans', 'timestamp_sop'},
    'loop.experts': {'moss', 'pre_review', 'post_review', 'pre_adjustments', 'mode'},
    'loop.experts.moss': {'endpoint', 'timeout', 'generation'},
    'loop.experts.moss.generation': MOSS_GENERATION_FIELDS,
    'dsh': {'router_protocol', 'bundle_dir', 'timeout_seconds', 'tool_timeout_seconds', 'runtime_dir',
            'model', 'reasoning_effort', 'base_url', 'api_key_env', 'api_key_file', 'max_tokens', 'compaction'},
    'dsh.compaction': {'threshold_ratio', 'retain_ratio', 'headroom_tokens', 'max_tokens'},
    'limits': {'python_timeout_seconds', 'max_tool_calls', 'max_engine_calls'},
    'render_limits': {'max_duration_seconds', 'max_samples'},
    'dsp': set(),
    'beats': {'python', 'checkpoint', 'timeout_seconds'},
    'model_services': {'enabled', 'on_demand', 'state_dir', 'mode', 'connection_file', 'artifact_root',
                       'deployment_id', 'code_snapshot_id', 'identity_file', 'max_upload_bytes', 'upload_timeout'},
}
INT_FIELDS = {'max_steps', 'max_inline_bytes', 'max_tokens', 'headroom_tokens',
              'python_timeout_seconds', 'max_tool_calls', 'max_engine_calls', 'max_samples', 'max_upload_bytes'}
NUMBER_FIELDS = {'temperature', 'text_temperature', 'threshold_ratio', 'retain_ratio', 'timeout', 'timeout_seconds',
                 'tool_timeout_seconds', 'window_seconds', 'total_timeout_seconds',
                 'max_request_audio_seconds', 'max_duration_seconds', 'upload_timeout'}
NULLABLE_PATHS = {'api_key_file', 'runtime_dir', 'worker_log', 'state_dir', 'sessions_dir'}


def configuration_fields():
    from speech_agent.models.registry import MODELS
    return {**FIELDS, **{name: spec.fields for name, spec in MODELS.items()}}


def validate_shape(config):
    """Reject misspellings before merging; validate the surviving values afterward."""
    if not isinstance(config, dict):
        raise ValueError('Project configuration must be an object')
    fields = configuration_fields()
    top = {name for name in fields if '.' not in name} | {'plugins', 'sessions_dir', '_installation'}
    unknown = config.keys() - top
    if unknown:
        raise ValueError(f'Unknown configuration {sorted(unknown)[0]}')

    def section(value, name):
        if not isinstance(value, dict):
            raise ValueError(f'{name} must be an object')
        unknown = value.keys() - fields[name]
        if unknown:
            raise ValueError(f'Unknown configuration {name}.{sorted(unknown)[0]}')
        for key, item in value.items():
            nested = name + '.' + key
            if nested in fields:
                section(item, nested)

    for name, value in config.items():
        if name in fields:
            section(value, name)
        elif name == 'plugins':
            validate_plugin_settings(value)


def validate_types(config):
    fields = configuration_fields()
    def value_type(key, value, label):
        from speech_agent.models.registry import MODELS
        spec = MODELS.get(label.split('.')[0])
        kind = spec.field_types.get(key, 'text') if spec else None
        if kind is not None:
            valid = {
                'bool': lambda: isinstance(value, bool),
                'int': lambda: isinstance(value, int) and not isinstance(value, bool),
                'number': lambda: isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value),
                'text': lambda: isinstance(value, str) and bool(value.strip()),
                'nullable_text': lambda: value is None or isinstance(value, str) and bool(value.strip()),
            }[kind]()
            if not valid:
                raise ValueError(f'{label} must be {kind}')
            return
        if label in {'loop.router_tools', 'loop.worker_tools'}:
            role = key.removesuffix('_tools')
            known = role_tool_names(role, TOOLS)
            if (not isinstance(value, list) or any(not isinstance(name, str) or name not in known for name in value)
                    or len(set(value)) != len(value)):
                raise ValueError(f'{label} must list distinct known {role} tool names')
            return
        if key in INT_FIELDS:
            valid = isinstance(value, int) and not isinstance(value, bool)
            expected = 'an integer'
        elif key in NUMBER_FIELDS:
            valid = isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
            expected = 'a finite number'
        elif key in {'pre_review', 'post_review', 'pre_adjustments', 'staged_planning', 'worker_python_loop', 'delivery_gate', 'require_moss_for_auk', 'pass_original_request', 'require_listen_before_edit', 'grounding_skills', 'readonly_inspect_worker', 'transcript_boundary_guard', 'moss_tolerant_parse', 'sam_expose_spans', 'timestamp_sop'}:
            valid = isinstance(value, bool)
            expected = 'a boolean'
        elif key in {'enabled', 'on_demand'}:
            valid = isinstance(value, list) and all(isinstance(v, str) and v.strip() for v in value)
            expected = 'a list of nonempty strings'
        else:
            valid = (value is None and key in NULLABLE_PATHS) or (isinstance(value, str) and bool(value.strip()))
            expected = 'nonempty text' + (' or null' if key in NULLABLE_PATHS else '')
        if not valid:
            raise ValueError(f'{label} must be {expected}')
        if label == 'loop.experts.mode' and value not in {'dual', 'qwen_only'}:
            raise ValueError('loop.experts.mode must be dual or qwen_only')
        if label == 'model_services.mode' and value not in {'local', 'remote'}:
            raise ValueError('model_services.mode must be local or remote')
        if label == 'dsh.reasoning_effort' and value not in {'off', 'low', 'high', 'max'}:
            raise ValueError(f'{label} must be one of: off, low, high, max')
        if label == 'dsh.router_protocol' and value not in {'deepseek', 'openai-completions'}:
            raise ValueError('dsh.router_protocol must be deepseek or openai-completions')
        if label in {'loop.max_steps','dsh.max_tokens','dsh.compaction.max_tokens','limits.python_timeout_seconds'} and value < 1:
            raise ValueError(f'{label} must be >= 1')
        if label=='dsh.compaction.headroom_tokens' and value<0:
            raise ValueError(f'{label} must be >= 0')
        if key in {'threshold_ratio','retain_ratio'} and not 0<value<=1:
            raise ValueError(f'{label} must be in (0, 1]')

    def validate_section(name, values):
        if name == 'loop.experts.moss.generation':
            validate_moss_generation(values)
            return
        for key, value in values.items():
            label = name + '.' + key
            if label in fields:
                validate_section(label, value)
            else:
                value_type(key, value, label)

    for name, values in config.items():
        if name == 'plugins':
            continue  # Validated with tool ownership by validate_plugin_settings.
        if name in fields:
            validate_section(name, values)
        elif name == 'sessions_dir':
            value_type(name, values, name)

    compact=config.get('dsh',{}).get('compaction',{})
    if compact.get('retain_ratio',0.16)>=compact.get('threshold_ratio',0.8):
        raise ValueError('dsh.compaction.retain_ratio must be less than threshold_ratio')
