#!/usr/bin/env python3
"""Launch dsh's supported headless runner with only project audio tools."""
from __future__ import annotations
import json
import os
from pathlib import Path
import subprocess

V1 = Path(__file__).resolve().parents[1]


def build_profile(source: Path, plugins: Path, model: str) -> list[dict]:
    """Build the complete Cordis composition over an empty profile."""
    locations = {
        'cordis-plugin-timer': 'vendor/timer', 'dsh-llm': 'packages/llm/llm',
        'dsh-deepseek-llm-api-extensions': 'packages/llm/deepseek-llm-api-extensions',
        'dsh-session-log-deepseek': 'packages/session/session-log-deepseek',
        'dsh-session': 'packages/core/session', 'dsh-session-projection': 'packages/session/session-projection',
        'dsh-llm-deepseek': 'packages/llm/llm-deepseek', 'dsh-agent-default-model': 'packages/core/agent-default-model',
        'dsh-system-prompt': 'packages/core/system-prompt', 'dsh-tools': 'packages/core/tools',
        'dsh-agent': 'packages/core/agent', 'dsh-llm-retry': 'packages/llm/llm-retry',
        'dsh-agent-loop': 'packages/core/agent-loop',
        'dsh-session-persistence-jsonl': 'packages/session/session-persistence-jsonl',
        'dsh-headless': 'packages/bundle/headless', 'dsh-headless/startup': 'packages/bundle/headless',
    }
    def row(ident, package, config=None):
        filename = 'startup.ts' if package.endswith('/startup') else 'index.ts'
        result = {'id': ident, 'name': str(source / locations[package] / 'src' / filename)}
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
        row('llm-deepseek', 'dsh-llm-deepseek', {'apiKeyEnv': 'DEEPSEEK_API_KEY', 'protocol': 'chat-completions',
            'defaultContextWindow': 128000, 'maxTokens': 8192, 'streamIdleTimeoutMs': 120000}),
        row('agent-default-model', 'dsh-agent-default-model', {'provider': 'deepseek-official', 'model': model}),
        row('system-prompt', 'dsh-system-prompt', {'includeHarnessIdentity': False, 'includeRuntimeContext': False,
            'personaPrefix': (V1 / 'skills/speech-editing/SKILL.md').read_text()}),
        row('tools', 'dsh-tools', {'mode': 'native'}),
        row('agent', 'dsh-agent'),
        row('llm-retry', 'dsh-llm-retry'),
        row('agent-loop', 'dsh-agent-loop', {'agents': [], 'maxParallelToolCalls': 1}),
        row('sessions', 'dsh-session-persistence-jsonl', {'compression': 'none'}),
    ]
    for plugin in ('editing', 'planning', 'mixing'):
        rows.append({'id': 'speech-' + plugin, 'name': str(plugins / plugin / 'index.ts')})
    rows += [row('headless-startup', 'dsh-headless/startup'), row('headless-runner', 'dsh-headless')]
    # Runner settings are supplied by the startup service using !!js in the YAML writer.
    return [{'insert': rows}]


def _write_profile(path: Path, tree: list[dict], workspace: Path):
    """JSON is YAML; only startup references require native Cordis JS expressions."""
    rows = tree[0]['insert']
    next(r for r in rows if r['id'] == 'sessions')['config']['root'] = str(workspace / '.dsh/sessions')
    lines = ['- insert:']
    for row in rows:
        lines.append('    - id: ' + row['id'])
        lines.append('      name: ' + json.dumps(row['name']))
        if row['id'] == 'headless-runner':
            lines += ['      inject: [headlessStartup, speechEditingReady, speechPlanningReady, speechMixingReady]', '      config:',
                      '        task: !!js ctx.headlessStartup.task',
                      '        json: !!js ctx.headlessStartup.json']
        elif 'config' in row:
            lines.append('      config: ' + json.dumps(row['config'], ensure_ascii=False))
    path.write_text('\n'.join(lines) + '\n')


def resolve_runtime(config: dict) -> dict:
    """Single source of truth for launch, doctor and recorded provenance."""
    try:
        return dict(config['_installation']['dsh'])
    except (KeyError, TypeError) as exc:
        raise ValueError('Missing resolved installation; use ./run') from exc


def prepare_launch(task: str, workspace: Path, backend_url: str, token: str, config: dict) -> dict:
    """Prepare a profile without storing any credentials in files."""
    workspace = Path(workspace).resolve()
    settings = config['dsh']
    facts=resolve_runtime(config)
    source=Path(facts['source_dir']);node=facts['node_path']
    profile = workspace / '.dsh/profiles/speech-agent'
    profile.mkdir(parents=True, exist_ok=True)
    (profile / 'package.json').write_text(json.dumps({'name': 'speech-agent-profile', 'private': True, 'type': 'module',
        'dsh': {'profile': {'bundles': []}}}, indent=2) + '\n')
    tree = build_profile(source, V1 / 'plugins', config['deepseek']['model'])
    _write_profile(profile / 'cordis.patch.yml', tree, workspace)
    env = dict(os.environ)
    deepseek = config.get('deepseek', {})
    if deepseek.get('base_url'):
        env['DEEPSEEK_BASE_URL'] = deepseek['base_url']
    if deepseek.get('api_key_env') and os.environ.get(deepseek['api_key_env']):
        env['DEEPSEEK_API_KEY'] = os.environ[deepseek['api_key_env']]
    env.update({'DSH_HOME': str(workspace / '.dsh'), 'SPEECH_AGENT_URL': backend_url,
                'SPEECH_AGENT_TOKEN': token, 'TSX_TSCONFIG_PATH': str(source / 'tsconfig.json'),
                'SPEECH_AGENT_TOOL_TIMEOUT_MS': str(settings.get('tool_timeout_seconds', 1800) * 1000),
                'DSH_DISABLE_TELEMETRY': '1'})
    env['PATH'] = str(Path(node).parent) + os.pathsep + env.get('PATH', '')
    command = [node, '--import', str(source / 'node_modules/tsx/dist/esm/index.mjs'),
               str(source / 'apps/cli/src/bin.ts'), '--profile', 'speech-agent', '--json', '-']
    return {'command': command, 'cwd': str(workspace), 'env': env, 'input': task,
            'timeout': settings.get('timeout_seconds', 7200)}


def run_dsh(task: str, workspace: Path, backend_url: str, token: str, config: dict) -> subprocess.CompletedProcess[str]:
    """Run one task; structured stdout and full session JSONL remain available."""
    prepared = prepare_launch(task, workspace, backend_url, token, config)
    return subprocess.run(prepared['command'], cwd=prepared['cwd'], env=prepared['env'], input=task,
                          text=True, capture_output=True, timeout=prepared['timeout'])

