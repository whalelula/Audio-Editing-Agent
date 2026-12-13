#!/usr/bin/env python3
"""Launch the official dsh session controller with project audio tools."""
from __future__ import annotations
import json
import os
from pathlib import Path
import subprocess
import uuid

from speech_agent.execution.catalogue import load_plugins, require_task_tools
from speech_agent.dsh.task_context import skill_options

V1 = Path(__file__).resolve().parents[2]

READY_SERVICES = {'python': 'speechPythonReady', 'separation': 'speechSeparationReady', 'editing': 'speechEditingReady',
                  'generation': 'speechGenerationReady', 'dsp': 'speechDspReady',
                  'playing': 'speechPlayingReady',
                  'omni-lens': 'omniLensReady', 'moss-transcribe': 'mossTranscribeReady', 'workflow': 'speechWorkflowReady'}


def audio_ready(rows):
    ids = {row['id'] for row in rows}
    return (['speechTaskContextReady'] + [ready for name, ready in READY_SERVICES.items()
                                        if 'speech-' + name in ids]
            + (['speechSubagentsReady'] if 'audio-subagent-context' in ids else []))


def build_profile(source: Path, plugins: Path, model: str, config: dict | None = None) -> list[dict]:
    """Build the complete Cordis composition over an empty profile."""
    config = config or {}
    core_skill, skill_dirs = skill_options(config)
    persona_file = Path(config.get('dsh', {}).get('persona_file', V1/'resources/prompts/persona.md'))
    persona = persona_file.read_text()
    audio_plugins = load_plugins(config)
    subagents = config.get('dsh', {}).get('subagents', {})
    workers_enabled = subagents.get('enabled', True)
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
            'apiKeyEnv': 'SPEECH_DSH_API_KEY', 'maxTokens': config.get('dsh', {}).get('max_tokens', 8192),
            'reasoningEffort': config.get('dsh', {}).get('reasoning_effort', 'high'),
            'streamIdleTimeoutMs': 120000}),
        row('agent-default-model', 'dsh-agent-default-model', {'provider': 'deepseek-official', 'model': model}),
        row('system-prompt', 'dsh-system-prompt', {'includeHarnessIdentity': True, 'includeRuntimeContext': True,
            'personaPrefix': persona, 'personaSuffix': 'Your working directory is {{cwd}}.'}),
        row('tools', 'dsh-tools', {'mode': 'native'}),
        row('agent', 'dsh-agent'),
        row('llm-retry', 'dsh-llm-retry'),
        row('agent-loop', 'dsh-agent-loop', {'agents': [], 'maxParallelToolCalls': 1}),
        row('skill', 'dsh-skill'),
        row('skill-filesystem', 'dsh-skill-filesystem', {'includeDefaultRoots': False,
                                                      'customSkillDirs': skill_dirs, 'watch': False}),
        row('tool-skill', 'dsh-tool-skill'),
        row('tool-todo', 'dsh-tool-todo', {'allowParallelInProgress': False}),
        row('sessions', 'dsh-session-persistence-jsonl', {'compression': 'none'}),
        {'id': 'audio-task-context', 'name': str(plugins/'task-context/index.js'),
         'config': {'coreSkill': core_skill}},
    ]
    for plugin, data in audio_plugins.items():
        rows.append({'id': 'speech-' + plugin, 'name': str(plugins / plugin / 'index.js'),
                     'config': {'systemPrompt': data['system'],
                                'toolNames': [tool['name'] for tool in data['tools']]}})
    if workers_enabled:
        allowed = ['skill', 'todo_write'] + [tool['name']
            for domain, data in audio_plugins.items() for tool in data['tools']
            if domain not in {'playing', 'workflow'} or tool['name'] == 'playing_inspect']
        worker_persona = Path(subagents.get('persona_file', V1/'resources/prompts/subagent-persona.md')).read_text()
        rows += [row('subagents', 'dsh-subagent', {'maxDepth': 1}),
                 row('subagent-spawn', 'dsh-subagent-spawn-in-process', {'providerName': 'spawn'}),
                 row('subagent-fork', 'dsh-subagent-fork-in-process', {'providerName': 'fork'})]
        for provider, tool in [('spawn', 'subagent'), ('fork', 'subagent_fork')]:
            worker = row('tool-' + tool, 'dsh-tool-subagent', {
                'provider': provider, 'toolName': tool, 'enableRunInBackground': False,
                'maxDepth': 1, 'persona': worker_persona, 'toolFilter': {'allow': allowed}})
            worker['inject'] = audio_ready(rows)
            rows.append(worker)
        rows.append({'id': 'audio-subagent-context', 'name': str(plugins/'subagent-context/index.js')})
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
            for key, value in config.get('dsh', {}).get('compaction', {}).items()
            for parts in [key.split('_')]}),
        {'id': 'session-control', 'name': str(plugins / 'session-control/index.js'),
         'inject': audio_ready(rows)},
    ]
    # Register the project context wrapper before official compaction hooks.
    next(item for item in rows if item['id'] == 'compaction')['inject'] = ['speechTaskContextReady']
    return [{'insert': rows}]


def _write_profile(path: Path, tree: list[dict], workspace: Path, *, home: Path | None = None, store: Path | None = None):
    """Write the private profile using JSON values valid in YAML."""
    rows = tree[0]['insert']
    home = home or workspace / '.dsh'
    next(r for r in rows if r['id'] == 'sessions')['config']['root'] = str(store or home / 'sessions')
    next(r for r in rows if r['id'] == 'storage-json')['config']['root'] = str(home / 'storages')
    lines = ['- insert:']
    for row in rows:
        lines.append('    - id: ' + row['id'])
        lines.append('      name: ' + json.dumps(row['name']))
        if row.get('inject'):
            lines.append('      inject: ' + json.dumps(row['inject']))
        if 'config' in row:
            lines.append('      config: ' + json.dumps(row['config'], ensure_ascii=False))
    path.write_text('\n'.join(lines) + '\n')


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
        'dsh': {'profile': {'bundles': []}}}, indent=2) + '\n')
    (profile / 'node_modules').symlink_to(source / 'node_modules', target_is_directory=True)
    tree = build_profile(source, source / 'audio-plugins/lib', settings.get('model', 'deepseek-flash'), config)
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
