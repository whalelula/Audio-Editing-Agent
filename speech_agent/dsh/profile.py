#!/usr/bin/env python3
"""Launch the official dsh session controller with project audio tools."""
from __future__ import annotations
import json
import os
from pathlib import Path
import subprocess
import uuid

from speech_agent.execution.catalogue import load_plugins, loop_tools, require_task_tools
from speech_agent.perception.config import resolve_qwen

READY_SERVICES = {'python': 'speechPythonReady', 'separation': 'speechSeparationReady', 'editing': 'speechEditingReady',
                  'generation': 'speechGenerationReady',
                  'moss-transcribe': 'mossTranscribeReady',
                  'workflow': 'speechWorkflowReady'}


def build_profile(source: Path, model: str, config: dict) -> list[dict]:
    """Configure official DSH services and patch the installed sound-editing bundle."""
    settings = config['dsh']
    loop = config['loop']

    def row(ident, package, config=None):
        name, _, entry = package.partition('/')
        result = {'id': ident, 'name': f'@deepseek-ai/{name}' + (f'/{entry}' if entry else '')}
        if config is not None:
            result['config'] = config
        return result
    rows = [
        row('timer', 'cordis-plugin-timer'),
        row('llm', 'dsh-llm'),
        row('deepseek-extensions', 'dsh-deepseek-llm-api-extensions'),
        row('session-log-deepseek', 'dsh-session-log-deepseek'),
        row('session', 'dsh-session'),
        row('session-projection', 'dsh-session-projection'),
        row('llm-deepseek', 'dsh-llm-deepseek-api-key', {
            'apiKeyEnv': 'SPEECH_DSH_API_KEY', 'maxTokens': settings.get('max_tokens', 8192),
            'reasoningEffort': settings.get('reasoning_effort', 'high'),
            'streamIdleTimeoutMs': 120000}),
        row('agent-default-model', 'dsh-agent-default-model', {'provider': 'deepseek-official', 'model': model}),
        row('system-prompt', 'dsh-system-prompt', {'includeHarnessIdentity': True, 'includeRuntimeContext': True,
            'personaSuffix': 'Your working directory is {{cwd}}.'}),
        row('tools', 'dsh-tools', {'mode': 'native'}),
        row('agent', 'dsh-agent'),
        row('llm-retry', 'dsh-llm-retry'),
        row('agent-loop', 'dsh-agent-loop', {'agents': [], 'maxParallelToolCalls': 1}),
        row('skill', 'dsh-skill'),
        row('tool-skill', 'dsh-tool-skill'),
        row('tool-todo', 'dsh-tool-todo', {'allowParallelInProgress': False}),
        row('sessions', 'dsh-session-persistence-jsonl', {'compression': 'none'}),
    ]
    if settings.get('router_protocol') == 'openai-completions':
        provider = 'deepseek-openai'
        adapter = next(r for r in rows if r['id'] == 'llm-deepseek')
        adapter.update(name='@deepseek-ai/dsh-llm-pi-ai', config={'providers': {provider: {
            'api': 'openai-completions', 'baseURL': settings['base_url'], 'apiKeyEnv': 'SPEECH_DSH_API_KEY',
            'models': [{'id': model, 'maxTokens': settings['max_tokens'], 'compat': {
                'maxTokensField': 'max_tokens', 'supportsDeveloperRole': False}}]}}})
        next(r for r in rows if r['id'] == 'agent-default-model')['config']['provider'] = provider
    audio_plugins = load_plugins(config)
    router_tools = loop_tools(config, 'router')
    worker_tools = loop_tools(config, 'worker')
    allowed = set(router_tools) | set(worker_tools)
    audio_plugins = {
        plugin: {**data, 'tools': tools}
        for plugin, data in audio_plugins.items()
        if (tools := [tool for tool in data['tools'] if tool['name'] in allowed])
    }
    rows += [
        row('credentials', 'dsh-credentials-local'),
        row('connection', 'dsh-client-connection'),
        row('commands', 'dsh-commands'),
        row('file-uploads', 'dsh-client-file-upload'),
        row('fs', 'dsh-fs-local'),
        row('attachments', 'dsh-attachment-local'),
        row('typert', 'dsh-typert-registry'),
        row('storage', 'dsh-storage'),
        row('storage-json', 'dsh-storage-json', {'root': str(source / 'storages')}),
        row('storage-domain', 'dsh-storage-domain', {'backend': 'json'}),
        row('workspace', 'dsh-workspace'),
        row('session-query', 'dsh-session-query-sqlite', {'path': ':memory:', 'openAt': 'never'}),
        row('token-meter', 'dsh-token-meter'),
        row('compaction', 'dsh-compaction-basic', {
            ''.join([parts[0], *[p.title() for p in parts[1:]]]): value
            for key, value in settings.get('compaction', {}).items()
            for parts in [key.split('_')]}),
    ]
    # Register the project context wrapper before official compaction hooks.
    next(item for item in rows if item['id'] == 'compaction')['inject'] = ['speechTaskContextReady']
    patches = [
        {'id': 'speech-' + plugin, 'disabled': False, 'config': {
            'systemPrompt': data['system'], 'toolNames': [tool['name'] for tool in data['tools']]}}
        for plugin, data in audio_plugins.items()
    ]
    qwen = resolve_qwen(config.get('qwen', {}))
    experts = loop.get('experts', {})
    staged_planning = loop.get('staged_planning', True)
    grounding_skills = loop.get('grounding_skills', False)
    if not staged_planning:
        if loop.get('worker_python_loop', False):
            router_preset = 'sound-router-worker-python'
            worker_preset = 'sound-worker-worker-python'
        else:
            router_preset = 'sound-router-pure'
            worker_preset = 'sound-worker-pure'
    elif grounding_skills:
        router_preset = 'sound-router-grounded'
        if loop.get('timestamp_sop', False):
            worker_preset = 'sound-worker-grounded-v3'
        elif loop.get('transcript_boundary_guard', False):
            worker_preset = 'sound-worker-grounded-v2'
        else:
            worker_preset = 'sound-worker-grounded'
    else:
        router_preset = 'sound-router'
        worker_preset = 'sound-worker'
    patches.append({'id': 'session-control', 'disabled': False,
        'inject': ['agentPresets', 'tools', 'llm', 'speechTaskContextReady',
                   *(READY_SERVICES[key] for key in audio_plugins)],
        'config': {'loop': {
            'routerPreset': router_preset, 'workerPreset': worker_preset, 'delegateTool': 'delegate_audio_edit',
            'routerTools': list(router_tools), 'workerTools': list(worker_tools), 'maxSteps': loop['max_steps'],
            'preReview': experts.get('pre_review', True),
            'postReview': experts.get('post_review', True),
            'preAdjustments': experts.get('pre_adjustments', True),
            'stagedPlanning': staged_planning,
            'passOriginalRequest': loop.get('pass_original_request', False),
            'requireListenBeforeEdit': loop.get('require_listen_before_edit', False),
            'readonlyInspectWorker': loop.get('readonly_inspect_worker', False),
            'qwen': {'timeoutMs': int(qwen['timeout_seconds'] * 1000)},
        }}})
    return [{'insert': rows}, *patches]


def _write_profile(path: Path, tree: list[dict], workspace: Path, *, home: Path | None = None, store: Path | None = None):
    """Write the private profile using JSON values valid in YAML."""
    rows = tree[0]['insert']
    home = home or workspace / '.dsh'
    next(r for r in rows if r['id'] == 'sessions')['config']['root'] = str(store or home / 'sessions')
    next(r for r in rows if r['id'] == 'storage-json')['config']['root'] = str(home / 'storages')
    path.write_text(json.dumps(tree, indent=2, ensure_ascii=False) + '\n')


def resolve_runtime(config: dict) -> dict:
    """Single source of truth for launch, doctor and recorded provenance."""
    try:
        return dict(config['_installation']['dsh'])
    except (KeyError, TypeError) as exc:
        raise ValueError('Missing resolved installation; use ./run') from exc


def prepare_session_launch(workspace: Path, backend_url: str, token: str, config: dict) -> dict:
    """Prepare a profile without storing any credentials in files."""
    workspace = Path(workspace).resolve()
    require_task_tools(config)
    settings = config['dsh']
    facts=resolve_runtime(config)
    source=Path(facts['source_dir']);node=facts['node_path']
    shared = config.get('_dsh_session', {})
    home = Path(shared.get('home', workspace.parent / '.speech-agent' / 'dsh-home')).resolve()
    store = Path(shared.get('store', workspace / '.dsh' / 'sessions')).resolve()
    cwd = Path(shared.get('cwd', workspace)).resolve()
    cwd.mkdir(parents=True, exist_ok=True)
    profile_name = 'speech-agent-' + uuid.uuid4().hex
    profile = home / 'profiles' / profile_name
    profile.mkdir(parents=True, exist_ok=True, mode=0o700)
    (profile / 'package.json').write_text(json.dumps({'name': profile_name, 'private': True, 'type': 'module',
        'dsh': {'profile': {'bundles': ['dsh-sound-editing']}}}, indent=2) + '\n')
    modules = profile / 'node_modules'
    modules.mkdir()
    (modules / '@deepseek-ai').symlink_to(source / 'node_modules/@deepseek-ai', target_is_directory=True)
    bundle = Path(settings.get('bundle_dir', source / 'project-python' / 'audio-plugins')).resolve(strict=True)
    (modules / 'dsh-sound-editing').symlink_to(bundle, target_is_directory=True)
    tree = build_profile(source, settings.get('model', 'deepseek-flash'), config)
    _write_profile(profile / 'cordis.patch.yml', tree, workspace, home=home, store=store)
    env = dict(os.environ)
    env['DEEPSEEK_BASE_URL'] = settings.get('base_url', 'https://api.deepseek.com/anthropic')
    key_ref = settings.get('api_key_env', 'DEEPSEEK_API_KEY')
    if os.environ.get(key_ref):
        env['SPEECH_DSH_API_KEY'] = os.environ[key_ref]
    else:
        env.pop('SPEECH_DSH_API_KEY', None)
    env.update({'DSH_HOME': str(home), 'SPEECH_AGENT_URL': backend_url,
                'SPEECH_AGENT_TOKEN': token,
                'SPEECH_AGENT_TOOL_TIMEOUT_MS': str(settings.get('tool_timeout_seconds', 1800) * 1000),
                'DSH_TELEMETRY_DISABLED': '1'})
    env['PATH'] = str(Path(node).parent) + os.pathsep + env.get('PATH', '')
    command = [node, facts.get('cli_path', str(source / 'node_modules/@deepseek-ai/dsh/lib/bin.js')),
               '--profile', profile_name]
    return {'command': command, 'cwd': str(cwd), 'env': env, 'profile_path': str(profile)}


def run_dsh(task: str, workspace: Path, backend_url: str, token: str, config: dict,
            *, on_event=None, root_id=None) -> subprocess.CompletedProcess[str]:
    """Run one turn through the same official controller used by chat."""
    from speech_agent.dsh.conversation import Conversation, ConversationError
    events = []
    callback_error = None
    def emit(event):
        nonlocal callback_error
        events.append(event)
        if on_event is not None and callback_error is None:
            try:
                on_event(event)
            except Exception as exc:
                callback_error = exc
                conversation.cancel()
    conversation = Conversation(config, workspace, root_id or 'session-' + uuid.uuid4().hex, backend_url, token)
    failure = None
    result = None
    try:
        conversation.start()
        result = conversation.run(task, on_event=emit)
        if callback_error is not None:
            raise callback_error
        emit({'type': 'final', **result})
        if callback_error is not None:
            raise callback_error
    except ConversationError as exc:
        if callback_error is not None:
            raise callback_error
        failure = str(exc)
    finally:
        conversation.close()
    # Native disposal can itself write stderr. Read only this invocation's log,
    # after the child exited and its file handle was closed.
    log = getattr(conversation, 'log_path', None)
    diagnostic = log.read_text(errors='replace') if log and log.exists() else ''
    returncode = 1 if failure is not None else result['returncode']
    if failure is None and returncode:
        failure = json.dumps(result.get('reason') or {'kind': 'error', 'message': 'DSH turn did not complete'},
                             ensure_ascii=False)
    if failure:
        diagnostic += ('\n' if diagnostic and not diagnostic.endswith('\n') else '') + failure + '\n'
    return subprocess.CompletedProcess(['dsh'], returncode,
        ''.join(json.dumps(event, ensure_ascii=False) + '\n' for event in events), diagnostic)
