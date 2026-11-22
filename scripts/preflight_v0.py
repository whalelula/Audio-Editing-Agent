#!/usr/bin/env python3
from __future__ import annotations
import argparse, json
from pathlib import Path
from speech_agent.configuration.loader import load_config, load_credentials
from speech_agent.installation.preflight import asset_checks, engine_checks
from speech_agent.installation.runtime import verify_runtime, task_runtime_config
from speech_agent.audio.storage import write_json

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config', type=Path, required=True)
    p.add_argument('--check-devices', action='store_true')
    p.add_argument('--output-file', type=Path, required=True)
    args = p.parse_args()

    config = load_config(args.config)
    checks = []
    try:
        verify_runtime(task_runtime_config(config))
        checks.append({'name': 'installation.runtime', 'ok': True, 'detail': 'Recorded installation and dependencies verified'})
    except Exception as exc:
        checks.append({'name': 'installation.runtime', 'ok': False, 'detail': str(exc)})

    checks.extend(asset_checks(config))
    for item in engine_checks(config):
        if not args.check_devices and (item['name'].endswith('.device') or item['name'].endswith('.judge_device')):
            item = {**item, 'ok': True, 'detail': item['detail'] + ' (skipped on CPU preflight)'}
        checks.append(item)

    creds = load_credentials({'dsh': config.get('dsh', {}), 'deepseek': config.get('deepseek', {}), 'qwen': config.get('qwen', {})})
    for name, ok in creds.items():
        checks.append({'name': f'{name}.credentials', 'ok': bool(ok), 'detail': 'configured' if ok else 'missing'})

    ready = all(c['ok'] for c in checks)
    report = {'ready': ready, 'check_devices': args.check_devices, 'checks': checks}
    write_json(args.output_file, report)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    return 0 if ready else 2

if __name__ == '__main__':
    raise SystemExit(main())
