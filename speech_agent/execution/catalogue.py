"""One capability selection for dsh registration, HTTP tools and execution checks.

Selection uses only the standard library so the environment launcher can read it.
Descriptions are loaded once by each running consumer, not watched for changes.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

from speech_agent.models.registry import enabled_engines
from speech_agent.execution.registry import CONTRACTS, PLUGIN_NAMES, PLUGIN_TOOLS, TOOLS

ROOT = Path(__file__).resolve().parents[2]
REQUIRED_TASK_TOOLS = frozenset({'workflow_finish', 'workflow_stop'})
PLUGIN_FIELDS = frozenset({'enabled', 'tools', 'system_file', 'tools_file'})


def validate_plugin_settings(plugins):
    if not isinstance(plugins, dict):
        raise ValueError('plugins must be an object')
    for name, options in plugins.items():
        label = f'plugins.{name}'
        if name not in PLUGIN_NAMES:
            raise ValueError(f'Unknown configuration {label}')
        if not isinstance(options, dict):
            raise ValueError(f'{label} must be an object')
        unknown = options.keys() - PLUGIN_FIELDS
        if unknown:
            raise ValueError(f'Unknown configuration {label}.{sorted(unknown)[0]}')
        if 'enabled' in options and not isinstance(options['enabled'], bool):
            raise ValueError(f'{label}.enabled must be a boolean')
        if 'tools' in options:
            names = options['tools']
            if (not isinstance(names, list) or
                    any(not isinstance(t, str) or t not in PLUGIN_TOOLS[name] for t in names) or
                    len(names) != len(set(names))):
                raise ValueError(f'{label}.tools must list distinct tools belonging to {name}')
        for field in ('system_file', 'tools_file'):
            if field in options and (not isinstance(options[field], str) or not options[field].strip()):
                raise ValueError(f'{label}.{field} must be a nonempty path')


def plugin_options(config):
    supplied = config.get('plugins', {})
    validate_plugin_settings(supplied)
    return {name: {
        'enabled': True, 'tools': list(PLUGIN_TOOLS[name]),
        'system_file': str(ROOT/'resources/prompts/plugins'/name/'system.md'),
        'tools_file': str(ROOT/'resources/prompts/plugins'/name/'tools.json'),
        **supplied.get(name, {}),
    } for name in PLUGIN_NAMES}


def selected_tools(config):
    engines = set(enabled_engines(config))
    return tuple(tool for options in plugin_options(config).values() if options['enabled']
                 for tool in options['tools']
                 if TOOLS[tool].model is None or TOOLS[tool].model in engines)


# These bundled DSH tools have no Python audio-tool contract.
LOOP_DSH_TOOLS = {
    'router': ('skill', 'todo_write', 'delegate_audio_edit'),
    'worker': ('skill', 'ask_listener_experts'),
}


def role_tool_names(role, audio_tools):
    names = set(audio_tools).union(LOOP_DSH_TOOLS[role])
    if role == 'worker':
        names.difference_update(REQUIRED_TASK_TOOLS)
    return names


def loop_tools(config, role):
    """Keep only explicitly authorized names provided by this deployment."""
    available = role_tool_names(role, selected_tools(config))
    return tuple(name for name in config['loop'][f'{role}_tools'] if name in available)


def required_engines(config):
    names = set(loop_tools(config, 'router')).union(loop_tools(config, 'worker'))
    needed = {TOOLS[name].model for name in names if name in TOOLS and TOOLS[name].model}
    return tuple(name for name in enabled_engines(config) if name in needed)


def require_task_tools(config):
    available = loop_tools(config, 'router')
    missing = REQUIRED_TASK_TOOLS - set(available)
    if missing:
        raise ValueError('run/chat requires enabled workflow tools: ' + ', '.join(sorted(missing)))


def _schema_target(schema, pointer, label):
    if not isinstance(pointer, str) or (pointer and not pointer.startswith('/')):
        raise ValueError(f'{label}: parameter path must be a JSON Pointer')
    target = schema
    try:
        for part in pointer.split('/')[1:] if pointer else []:
            part = part.replace('~1', '/').replace('~0', '~')
            target = target[int(part)] if isinstance(target, list) else target[part]
    except (KeyError, IndexError, ValueError, TypeError):
        raise ValueError(f'{label}: unknown parameter path {pointer}') from None
    if not isinstance(target, dict) or not any(key in target for key in ('type', '$ref', 'oneOf', 'anyOf')):
        raise ValueError(f'{label}: parameter path does not identify a schema: {pointer}')
    return target


def _described_tools(plugin, path, selected):
    try:
        descriptions = json.loads(Path(path).read_text())
    except (OSError, ValueError) as exc:
        raise ValueError(f'Cannot read plugins.{plugin}.tools_file {path}: {exc}') from exc
    if not isinstance(descriptions, dict):
        raise ValueError(f'{path}: expected descriptions keyed by tool name')
    result = {}
    for name, entry in descriptions.items():
        label = f'{path}: {name}'
        if name not in PLUGIN_TOOLS[plugin]:
            raise ValueError(f'{label}: unknown tool or tool belongs to another plugin')
        if not isinstance(entry, dict) or entry.keys() - {'description', 'parameter_descriptions'}:
            raise ValueError(f'{label}: expected description and optional parameter_descriptions')
        description = entry.get('description')
        if not isinstance(description, str) or not description.strip():
            raise ValueError(f'{label}: description must be nonempty text')
        parameters = entry.get('parameter_descriptions', {})
        if not isinstance(parameters, dict):
            raise ValueError(f'{label}: parameter_descriptions must be an object')
        tool = copy.deepcopy(CONTRACTS[name])
        tool['description'] = description
        for pointer, text in parameters.items():
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f'{label}: parameter description must be nonempty text')
            _schema_target(tool['input_schema'], pointer, label)['description'] = text
        result[name] = tool
    missing = set(selected) - result.keys()
    if missing:
        raise ValueError(f'{path}: missing descriptions for enabled tools: {", ".join(sorted(missing))}')
    return [result[name] for name in selected]


def load_plugins(config):
    """Return enabled domains and their text/contracts in configured tool order."""
    selected = set(selected_tools(config))
    result = {}
    for name, options in plugin_options(config).items():
        names = [tool for tool in options['tools'] if tool in selected]
        if not options['enabled'] or not names:
            continue
        try:
            system = Path(options['system_file']).read_text()
        except OSError as exc:
            raise ValueError(f'Cannot read plugins.{name}.system_file: {exc}') from exc
        result[name] = {'system': system, 'tools': _described_tools(name, options['tools_file'], names)}
    return result


def described_tools(config):
    return [tool for plugin in load_plugins(config).values() for tool in plugin['tools']]
