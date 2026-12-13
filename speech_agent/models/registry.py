"""Explicit, lightweight model definitions. Runtime imports happen only on dispatch."""
from __future__ import annotations

from dataclasses import dataclass, field
from importlib import import_module
from typing import Callable, Mapping


@dataclass(frozen=True)
class InstallationSpec:
    source: str
    python: str
    packages: str
    conda: str
    module: str
    imports: tuple[str, ...] = ()
    devices: tuple[str, ...] = ('device',)
    source_paths: tuple[str, ...] = ('src', '.')
    module_origin: str = 'source'


@dataclass(frozen=True)
class ValidationSpec:
    run: str | Callable
    requires_audio: bool = False


@dataclass(frozen=True)
class ModelSpec:
    name: str
    runtime: str | Callable
    operation: str
    port: int
    arguments: frozenset[str]
    field_types: Mapping[str, str]
    defaults: Mapping
    installation: InstallationSpec
    prompt_enhancement: bool = False
    validate: str | Callable | None = None
    assets: str | Callable | None = None
    extra_checks: str | Callable | None = None
    installed_defaults: Mapping = field(default_factory=dict)
    provenance: str | Callable | None = None
    validation: ValidationSpec | None = None
    enabled_by_default: bool = True

    @property
    def fields(self):
        return frozenset(self.field_types)


def implementation(target):
    if callable(target):
        return target
    module, attribute = target.split(':')
    return getattr(import_module(module), attribute)


MODELS: dict[str, ModelSpec] = {}


def register_model(spec):
    if spec.name in MODELS:
        raise ValueError(f'Model already registered: {spec.name}')
    MODELS[spec.name] = spec


def get_model(name):
    try:
        return MODELS[name]
    except KeyError:
        raise ValueError(f'Unknown model: {name}') from None


def model_names():
    return tuple(MODELS)


def enabled_engines(config):
    defaults = [name for name, spec in MODELS.items() if spec.enabled_by_default]
    values = config.get('model_services', {}).get('enabled', defaults)
    if (not isinstance(values, list) or any(not isinstance(v, str) or v not in MODELS for v in values)
            or len(set(values)) != len(values)):
        raise ValueError('model_services.enabled must list distinct known engine names')
    return tuple(values)


def on_demand_engines(config):
    enabled = enabled_engines(config)
    values = config.get('model_services', {}).get('on_demand', [])
    if (not isinstance(values, list) or
            any(not isinstance(value, str) or value not in MODELS for value in values) or
            len(set(values)) != len(values)):
        raise ValueError('model_services.on_demand must list distinct known engine names')
    outside = set(values) - set(enabled)
    if outside:
        raise ValueError(
            'model_services.on_demand must be a subset of model_services.enabled: '
            + ', '.join(sorted(outside)))
    return tuple(values)


def preloaded_engines(config):
    deferred = set(on_demand_engines(config))
    return tuple(name for name in enabled_engines(config) if name not in deferred)


register_model(ModelSpec(
    name='sam',
    validation=ValidationSpec('speech_agent.models.sam.validation:validate', requires_audio=True),
    runtime='speech_agent.models.sam.runtime:SamRuntime',
    operation='separate',
    port=18002,
    arguments=frozenset(['description']),
    field_types={'checkpoint': 'nullable_text',
     'clap_checkpoint': 'nullable_text',
     'device': 'text',
     'hf_cache': 'nullable_text',
     'judge_checkpoint': 'nullable_text',
     'judge_device': 'text',
     'offline': 'bool',
     'predict_spans': 'bool',
     'python': 'nullable_text',
     'reranking_candidates': 'int',
     'service_url': 'text',
     'span_checkpoint': 'nullable_text',
     't5_path': 'nullable_text',
     'timeout': 'number',
     'worker_log': 'nullable_text'},
    defaults={'service_url': 'http://127.0.0.1:18002',
     'timeout': 1800,
     'offline': True,
     'predict_spans': True,
     'reranking_candidates': 8},
    installation=InstallationSpec(
        source='sam',
        python='sam',
        packages='dependencies/environments/sam.lock',
        conda='dependencies/environments/sam.conda.lock',
        module='sam_audio',
        imports=('from torchcodec.decoders import AudioDecoder',),
        devices=('device', 'judge_device'),
    ),
    validate='speech_agent.models.sam.checks:validate_config',
    assets='speech_agent.models.sam.checks:asset_checks',
    extra_checks='speech_agent.models.sam.checks:dependency_checks',
))

register_model(ModelSpec(
    name='auk',
    validation=ValidationSpec('speech_agent.models.auk.validation:validate', requires_audio=True),
    runtime='speech_agent.models.auk.runtime:AukRuntime',
    operation='edit',
    port=18003,
    arguments=frozenset(['asr_backend', 'instruction', 'operation', 'target_duration', 'transcript']),
    field_types={'cfg_strength': 'number',
     'checkpoint': 'nullable_text',
     'config': 'nullable_text',
     'device': 'text',
     'dtype': 'text',
     'nfe': 'int',
     'offline': 'bool',
     'python': 'nullable_text',
     'qwen_path': 'nullable_text',
     'service_url': 'text',
     'timeout': 'number',
     'worker_log': 'nullable_text'},
    defaults={'service_url': 'http://127.0.0.1:18003',
     'dtype': 'bf16',
     'timeout': 1800,
     'offline': True},
    installation=InstallationSpec(
        source='auk',
        python='auk',
        packages='dependencies/environments/auk.lock',
        conda='dependencies/environments/auk.conda.lock',
        module='auk.infer.infer_auk',
        imports=(),
        devices=('device',),
    ),
    prompt_enhancement=True,
    assets='speech_agent.models.auk.checks:asset_checks',
))

register_model(ModelSpec(
    name='stable_audio',
    validation=ValidationSpec('speech_agent.models.stable_audio.validation:validate', requires_audio=False),
    runtime='speech_agent.models.stable_audio.runtime:StableAudioRuntime',
    operation='generate',
    port=18004,
    arguments=frozenset(['instruction',
     'operation',
     'regions',
     'source_description',
     'strength',
     'target_duration']),
    field_types={'checkpoint': 'nullable_text',
     'config': 'nullable_text',
     'device': 'text',
     'dtype': 'text',
     'model': 'text',
     'offline': 'bool',
     'pe_config': 'nullable_text',
     'python': 'nullable_text',
     'service_url': 'text',
     'steps': 'int',
     't5_path': 'nullable_text',
     'timeout': 'number',
     'worker_log': 'nullable_text'},
    defaults={'service_url': 'http://127.0.0.1:18004',
     'model': 'medium',
     'dtype': 'fp16',
     'steps': 8,
     'timeout': 1800,
     'offline': True,
     'pe_config': '../resources/prompts/stable_audio_pe.json'},
    installation=InstallationSpec(
        source='stable_audio',
        python='stable_audio',
        packages='dependencies/environments/stable_audio.lock',
        conda='dependencies/environments/stable_audio.conda.lock',
        module='stable_audio_3',
        imports=('from flash_attn import flash_attn_func',),
        devices=('device',),
    ),
    prompt_enhancement=True,
    assets='speech_agent.models.stable_audio.checks:asset_checks',
    provenance='speech_agent.models.stable_audio.checks:weight_provenance',
))

register_model(ModelSpec(
    name='ace_step',
    validation=ValidationSpec('speech_agent.models.ace_step.validation:validate', requires_audio=False),
    runtime='speech_agent.models.ace_step.device:create_runtime',
    operation='generate',
    port=18005,
    arguments=frozenset(['bpm',
     'end',
     'flow_conditioning',
     'instruction',
     'instrumental',
     'keyscale',
     'lyrics',
     'operation',
     'reference_audio_path',
     'source_description',
     'source_lyrics',
     'start',
     'strength',
     'target_duration',
     'timesignature',
     'track_classes',
     'track_name',
     'vocal_language']),
    field_types={'batch_size': 'int',
     'cfg': 'number',
     'checkpoint_root': 'nullable_text',
     'device': 'text',
     'dtype': 'text',
     'flow_shift': 'number',
     'flow_steps': 'int',
     'lm_backend': 'text',
     'lm_model': 'text',
     'max_duration': 'number',
     'model': 'text',
     'offline': 'bool',
     'offload_dit_to_cpu': 'bool',
     'offload_to_cpu': 'bool',
     'pe_config': 'nullable_text',
     'python': 'nullable_text',
     'service_url': 'text',
     'shift': 'number',
     'steps': 'int',
     'timeout': 'number',
     'worker_log': 'nullable_text'},
    defaults={'service_url': 'http://127.0.0.1:18005',
     'model': 'acestep-v15-base',
     'lm_model': 'acestep-5Hz-lm-1.7B',
     'lm_backend': 'pt',
     'dtype': 'bf16',
     'steps': 50,
     'flow_steps': 60,
     'shift': 1.0,
     'cfg': 7.0,
     'max_duration': 600,
     'batch_size': 1,
     'offload_to_cpu': False,
     'offload_dit_to_cpu': False,
     'timeout': 1800,
     'offline': True,
     'pe_config': '../resources/prompts/ace_step_pe.json',
     'flow_shift': 3.0},
    installation=InstallationSpec(
        source='ace_step',
        python='ace_step',
        packages='dependencies/environments/ace_step.lock',
        conda='dependencies/environments/ace_step.conda.lock',
        module='acestep.handler',
        imports=('from acestep.llm_inference import LLMHandler',
         'from acestep.inference import generate_music',
         'from flash_attn import flash_attn_func'),
        devices=('device',),
    ),
    prompt_enhancement=True,
    assets='speech_agent.models.ace_step.checks:asset_checks',
    provenance='speech_agent.models.ace_step.checks:weight_provenance',
    installed_defaults={'checkpoint_root': 'ace_step/checkpoints'},
))

register_model(ModelSpec(
    name='muscriptor', runtime='speech_agent.models.muscriptor.runtime:MuScriptorRuntime',
    operation='transcribe', port=18006, arguments=frozenset({'instruments'}),
    field_types={'checkpoint': 'nullable_text', 'device': 'text', 'offline': 'bool',
                 'python': 'nullable_text', 'service_url': 'text', 'timeout': 'number',
                 'worker_log': 'nullable_text', 'source_revision': 'text'},
    defaults={'service_url': 'http://127.0.0.1:18006', 'device': 'cuda:0',
              'timeout': 1800, 'offline': True,
              'source_revision': '7f213afecf23bd6a1b8672aa223690ee9807cefb'},
    installation=InstallationSpec(source='muscriptor', python='muscriptor',
        packages='dependencies/environments/muscriptor.lock',
        conda='dependencies/environments/muscriptor.conda.lock', module='muscriptor',
        imports=(), devices=('device',)),
    validate='speech_agent.models.muscriptor.checks:validate_config',
    assets='speech_agent.models.muscriptor.checks:asset_checks',
    provenance='speech_agent.models.muscriptor.checks:weight_provenance',
    validation=ValidationSpec('speech_agent.models.muscriptor.validation:validate', requires_audio=True),
    enabled_by_default=False,
))

register_model(ModelSpec(
    name='moss_music', runtime='speech_agent.models.moss_music.runtime:MossMusicRuntime',
    operation='analyze', port=18007, arguments=frozenset({'question','reference_path'}),
    field_types={'checkpoint':'nullable_text','device':'text','offline':'bool',
        'python':'nullable_text','service_url':'text','timeout':'number','worker_log':'nullable_text',
        'internal_port':'int','startup_timeout':'number'},
    defaults={'service_url':'http://127.0.0.1:18007','device':'cuda:0','timeout':1800,
              'startup_timeout':300,'internal_port':28007,'offline':True},
    installation=InstallationSpec(source='moss_music',python='moss_music',
        packages='dependencies/environments/moss_music.lock',
        conda='dependencies/environments/moss_music.conda.lock',module='sglang',
        imports=(),devices=('device',),source_paths=('python',)),
    validate='speech_agent.models.moss_music.checks:validate_config',
    assets='speech_agent.models.moss_music.checks:asset_checks',
    provenance='speech_agent.models.moss_music.checks:weight_provenance',
    validation=ValidationSpec('speech_agent.models.moss_music.validation:validate',requires_audio=True),
    installed_defaults={'checkpoint':'moss_music/checkpoints'},
    enabled_by_default=False,
))


register_model(ModelSpec(
    name='yue2',
    runtime='speech_agent.models.yue2.runtime:YuE2Runtime',
    operation='generate',
    port=18009,
    arguments=frozenset({
        'instruction', 'style', 'lyrics', 'cot', 'abc', 'instrumental',
        'operation', 'source_description', 'cfg_scale', 'semantic_temperature',
        'auto_transcribed_abc',
    }),
    field_types={
        'backend': 'text', 'device': 'text', 'dtype': 'text',
        'memory_budget_gib': 'number', 'model_path': 'text', 'offline': 'bool',
        'offload_ar': 'bool', 'pe_config': 'nullable_text', 'python': 'nullable_text',
        'quantization': 'text', 'service_url': 'text', 'source_revision': 'text',
        'timeout': 'number', 'vae_path': 'text', 'verify_hashes': 'bool',
        'worker_log': 'nullable_text',
    },
    defaults={
        'service_url': 'http://127.0.0.1:18009',
        'model_path': '../../models/YuE2-3B',
        'vae_path': '../../models/YuE2-Vae',
        'device': 'cuda:0',
        'dtype': 'bf16',
        'memory_budget_gib': 24,
        'backend': 'torch',
        'quantization': 'none',
        'offload_ar': False,
        'verify_hashes': True,
        'timeout': 3600,
        'offline': True,
        'pe_config': '../resources/prompts/yue2_pe.json',
        'source_revision': '1647252d68b70cbead046ffd3f7caf036dde47ee',
    },
    installation=InstallationSpec(
        source='yue2', python='yue2',
        packages='dependencies/environments/yue2.lock',
        conda='dependencies/environments/stable_audio.conda.lock',
        module='yue2',
        imports=('from yue2 import YuE2Pipeline',),
        devices=('device',),
        source_paths=('src', '.'),
    ),
    prompt_enhancement=True,
    validate='speech_agent.models.yue2.checks:validate_config',
    assets='speech_agent.models.yue2.checks:asset_checks',
    provenance='speech_agent.models.yue2.checks:weight_provenance',
    validation=ValidationSpec('speech_agent.models.yue2.validation:validate'),
    enabled_by_default=False,
))

register_model(ModelSpec(
    name='sheetsage2',
    runtime='speech_agent.models.sheetsage2.runtime:SheetSage2Runtime',
    operation='transcribe',
    port=18010,
    arguments=frozenset({'melody_only', 'preset', 'max_seconds'}),
    field_types={
        'base_model_path': 'text', 'checkpoint': 'text', 'device': 'text',
        'dtype': 'text', 'ffmpeg': 'text', 'mert_revision': 'text',
        'offline': 'bool', 'python': 'nullable_text', 'service_url': 'text',
        'source_revision': 'text', 'timeout': 'number', 'weight_revision': 'text',
        'worker_log': 'nullable_text',
    },
    defaults={
        'service_url': 'http://127.0.0.1:18010',
        'checkpoint': '../../models/SheetSage2',
        'base_model_path': '../../models/MERT-v2-FullSong',
        'device': 'cuda:0',
        'dtype': 'bf16',
        'ffmpeg': 'ffmpeg',
        'timeout': 3600,
        'offline': True,
        'source_revision': '1647252d68b70cbead046ffd3f7caf036dde47ee',
        'weight_revision': 'b83c3d79a6d98bcffaf8f9ed112c90aa887887bc',
        'mert_revision': 'd8ba1c745e733b3908ce6ad16ebeb17ac7600a42',
    },
    installation=InstallationSpec(
        source='sheetsage2', python='sheetsage2',
        packages='dependencies/environments/sheetsage2.lock',
        conda='dependencies/environments/sheetsage2.conda.lock',
        module='transformers',
        module_origin='environment',
        imports=('from transformers import AutoModel',
                 'import mir_eval', 'import pretty_midi', 'import soundfile'),
        devices=('device',),
    ),
    validate='speech_agent.models.sheetsage2.checks:validate_config',
    assets='speech_agent.models.sheetsage2.checks:asset_checks',
    provenance='speech_agent.models.sheetsage2.checks:weight_provenance',
    validation=ValidationSpec(
        'speech_agent.models.sheetsage2.validation:validate', requires_audio=True),
    enabled_by_default=False,
))


register_model(ModelSpec(
    name='moss_transcribe', runtime='speech_agent.models.moss_transcribe.runtime:MossTranscribeRuntime',
    validation=ValidationSpec('speech_agent.models.moss_transcribe.validation:validate', requires_audio=True),
    operation='transcribe', port=18008, arguments=frozenset(),
    field_types={'checkpoint': 'nullable_text', 'device': 'text', 'max_new_tokens': 'int',
                 'python': 'nullable_text', 'service_url': 'text', 'timeout': 'number',
                 'worker_log': 'nullable_text'},
    defaults={'service_url': 'http://127.0.0.1:18008', 'device': 'cuda:0', 'timeout': 1800},
    installation=InstallationSpec(source='moss_transcribe', python='moss_transcribe',
        packages='dependencies/environments/moss_transcribe.lock',
        conda='dependencies/environments/moss_transcribe.conda.lock',
        module='configuration_moss_transcribe_diarize', source_paths=('.',)),
    enabled_by_default=False,
))
