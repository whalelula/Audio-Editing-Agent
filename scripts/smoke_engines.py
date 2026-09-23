#!/usr/bin/env python3
"""Real local model smoke; offline AuK path tests inference, not PE or API quality."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from speech_agent.engines import EngineManager, JsonlWorker
from speech_agent.engines.errors import redact_secrets
from speech_agent.config import load_config, load_credentials


def main():
    import numpy as np
    import soundfile as sf
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path)
    parser.add_argument('--audio', type=Path, required=True)
    parser.add_argument('--engine', choices=['sam', 'auk', 'all'], default='all')
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--live-pe', action='store_true', help='Use live Qwen transcript and DeepSeek PE')
    args = parser.parse_args()
    output = Path(args.output_dir).resolve()
    if output.exists() and any(output.iterdir()):
        parser.error('--output-dir must be empty; previous diagnostics are preserved')
    output.mkdir(parents=True, exist_ok=True)
    CONFIG = load_config(args.config)
    from speech_agent.cli import verify_runtime
    verify_runtime(CONFIG)
    load_credentials(CONFIG)
    CONFIG['worker_log_dir'] = str(output / 'logs')
    original = args.audio.expanduser().resolve()
    audio, rate = sf.read(original, always_2d=True, dtype='float32')
    # Keep short validation affordable; this is a test fixture, never a production crop.
    fixture = output / 'smoke-source.wav'
    sf.write(fixture, audio[:rate * 4], rate, subtype='FLOAT')
    before = fixture.read_bytes()
    report = {'created_at': datetime.now(timezone.utc).isoformat(), 'input': str(fixture),
              'scope': ('Real local inference plus live Qwen transcription and DeepSeek PE' if args.live_pe else
                        'Real local inference, no API/PE/semantic quality validation'), 'results': {}}
    with EngineManager(CONFIG) as manager:
        for engine in (['sam', 'auk'] if args.engine == 'all' else [args.engine]):
            started = time.monotonic()
            try:
                if engine == 'sam':
                    result = manager.separate(str(fixture), 'speech', str(output), seed=0)
                    paths = [result['target_path'], result['residual_path']]
                elif args.live_pe:
                    from speech_agent.perception import QwenPerception
                    perception = QwenPerception(CONFIG['qwen'])
                    transcript = perception.transcribe(fixture)
                    result = manager.edit(str(fixture), 'Change the emotion of the speech to happy.',
                                          str(output), seed=0, transcript=transcript)
                    result['metadata']['transcript'] = transcript
                    paths = [result['edited_path']]
                else:
                    cfg = CONFIG['auk']
                    helper = Path(__file__).resolve().parents[1] / 'tests/helpers/auk_diagnostic.py'
                    with JsonlWorker([cfg['python'], '-u', helper], cwd=cfg['repo'],
                                     timeout=cfg.get('timeout', 1800),
                                     log_path=output / 'logs/auk-diagnostic.log') as diagnostic:
                        result = diagnostic.request({
                            'config': cfg, 'source_path': str(fixture),
                            'instruction': 'Change the emotion of the speech to happy.',
                            'output_dir': str(output), 'seed': 0,
                            'deepseek': CONFIG.get('deepseek', {}), 'qwen': CONFIG.get('qwen', {}),
                        })
                    paths = [result['edited_path']]
                checks = []
                for path in paths:
                    generated, sr = sf.read(path, always_2d=True)
                    assert generated.size and np.isfinite(generated).all()
                    checks.append({'path': path, 'sample_rate': sr, 'frames': len(generated),
                                   'channels': generated.shape[1], 'peak': float(np.abs(generated).max())})
                assert fixture.read_bytes() == before
                report['results'][engine] = {'status': 'passed', 'seconds': time.monotonic() - started,
                                             'result': result, 'audio_checks': checks}
            except Exception as exc:
                report['results'][engine] = {'status': 'failed', 'seconds': time.monotonic() - started,
                                             'error': redact_secrets(f'{type(exc).__name__}: {exc}', CONFIG)}
            finally:
                # Independent smoke stages don't need to keep GPU memory occupied.
                manager.close()
            report_path = output / f'report-{args.engine}{"-live-pe" if args.live_pe else ""}.json'
            report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2))
            print(json.dumps({'engine': engine, **report['results'][engine]}, ensure_ascii=False), flush=True)
    return 0 if all(x['status'] == 'passed' for x in report['results'].values()) else 1


if __name__ == '__main__':
    raise SystemExit(main())
