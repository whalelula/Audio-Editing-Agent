"""Project CLI: doctor, autonomous run, and deterministic offline rendering."""
from __future__ import annotations
import argparse
import copy
import json
from pathlib import Path
import sys
import uuid

from speech_agent.configuration.loader import load_config, load_credentials, resolve_required_paths, safe_config
from speech_agent.audio import Project
from speech_agent.audio.storage import write_json
from speech_agent.models.errors import redact_secrets
from speech_agent.models.registry import model_names
from speech_agent.models.lifecycle import prepared_model_services


from speech_agent.installation.runtime import (doctor, task_runtime_config,
    verify_runtime, environment_record)
from speech_agent.interfaces.http import backend

def run_task(args,config):
    credentials=load_credentials({'dsh':config.get('dsh',{})})
    missing=[config[name].get('api_key_env',name)
             for name,ok in credentials.items() if not ok]
    if missing:
        raise ValueError('Missing API credentials: '+', '.join(missing))
    verify_runtime(task_runtime_config(config))
    with prepared_model_services(config):
        return _run_prepared_task(args, config)


def _run_prepared_task(args, config):
    from speech_agent.execution.catalogue import required_engines
    config = copy.deepcopy(config)
    resolve_required_paths(config, required_engines(config))
    from speech_agent.execution.tools import ToolExecutor
    from speech_agent.execution.router import ToolRouter
    from speech_agent.execution.runner import TurnRunner
    from speech_agent.interfaces.chat import show_event
    from speech_agent.dsh.profile import run_dsh
    from speech_agent.dsh.task_context import task_facts
    project = Project.create(args.output_dir, args.audio, config.get('render_limits'),
                             reference_audio=getattr(args, 'reference_audio', None))
    project.ffmpeg_path = config.get('dsp', {}).get('ffmpeg_path')
    write_json(project.root / 'runtime-config.json', safe_config(config))
    write_json(project.root / 'environment.json', environment_record(config))
    proxy = ToolRouter(config)
    root_id = 'session-' + uuid.uuid4().hex
    runner = TurnRunner(project, config, router=proxy, service_factory=ToolExecutor)
    def execute(context):
        with backend(proxy) as (url, token):
            def event(value):
                clean = json.loads(redact_secrets(json.dumps(value), config))
                show_event(clean, sys.stderr)
            result = run_dsh(task_facts(project, context), project.root, url, token, config,
                             on_event=event, root_id=root_id)
            for name, text in (('dsh-events.jsonl', result.stdout), ('dsh-stderr.log', result.stderr)):
                (project.root / 'logs' / name).write_text(redact_secrets(text, config))
            return {'returncode': result.returncode,
                    'reason': f'dsh exited with code {result.returncode}; see logs/dsh-stderr.log'}
    try:
        report = runner.run(args.instruction, execute, root_id=root_id, generation=1, output_dir=project.root)
    finally:
        # A single invocation has no later session activation to finish a delayed drain.
        runner.recover()
    write_json(project.root / 'report.json', report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report['status'] == 'completed' else 2


def main(argv=None):
    parser=argparse.ArgumentParser(description='Speech Editing Agent V1')
    parser.add_argument('--config',type=Path,help='JSON settings overriding defaults and config/local.json')
    commands=parser.add_subparsers(dest='command')
    chat=commands.add_parser('chat',help='Interactive editing sessions')
    chat.add_argument('--sessions-dir',type=Path,help='Session library (default: current directory/.speech-agent/sessions)')
    commands.add_parser('doctor',help='Check local paths, dependencies and credential presence without calling APIs')
    models=commands.add_parser('models',help='Manage persistent local model services')
    models.add_argument('action',choices=['start','status','stop','validate'])
    models.add_argument('--engine',choices=[*model_names(),'all'],default=None,
                        help='One engine or all; omitted uses model_services.enabled')
    models.add_argument('--audio',type=Path,help='Validation source recording (SAM/AuK); at most four seconds are copied')
    models.add_argument('--output-dir',type=Path,help='Validation: new or empty directory for preserved evidence')
    models.add_argument('--device',help='Validation: override all selected model/judge devices, e.g. cuda:5')
    run=commands.add_parser('run',help='Run one autonomous audio editing task')
    run.add_argument('--audio',type=Path,help='Input recording for editing; omit for generation')
    run.add_argument('--reference-audio',type=Path,help='Voice reference for zero-shot TTS; imported without playback')
    run.add_argument('--instruction',required=True)
    run.add_argument('--output-dir',type=Path,required=True,help='A new or empty project directory')
    render=commands.add_parser('render',help='Render an existing project offline without LLM calls')
    render.add_argument('--project',type=Path,required=True)
    args=parser.parse_args(argv)
    config={}
    try:
        config=load_config(args.config)
        if args.command in (None,'chat'):
            from speech_agent.interfaces.chat import run_chat
            return run_chat(args,config)
        if args.command=='models':
            from speech_agent.models.lifecycle import models_command
            if args.action == 'validate':
                from speech_agent.models.validation import validate_models
                result=validate_models(config, engine=args.engine, audio=args.audio,
                                       output_dir=args.output_dir, device=args.device)
            else:
                result=models_command(config,args.action,args.engine)
            print(json.dumps(result,ensure_ascii=False,indent=2))
            return 0 if result['ok'] else 2
        if args.command=='doctor':
            result=doctor(config); print(json.dumps(result,ensure_ascii=False,indent=2))
            return 0 if result['ready'] else 2
        if args.command=='render':
            project=Project(args.project)
            project.ffmpeg_path=config['dsp']['ffmpeg_path']
            result=project.export(); print(json.dumps(result,ensure_ascii=False,indent=2)); return 0
        return run_task(args,config)
    except Exception as exc:
        # Do not emit secret file contents or traceback locals.
        details='\n'.join([f'{type(exc).__name__}: {exc}', *getattr(exc, '__notes__', ())])
        message=redact_secrets(details,config)
        print(message,file=sys.stderr)
        return 2


if __name__=='__main__':
    raise SystemExit(main())
