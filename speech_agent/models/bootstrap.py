"""Standalone local service process; survives agent task completion."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import signal
import threading
from urllib.parse import urlsplit

from speech_agent.models.clients import JsonlWorker
from speech_agent.models.host import ModelHost
from speech_agent.models.service_http import make_server
from speech_agent.models.registry import get_model


def create_worker(config, engine, log_path, *, cwd=None):
    cfg = config[engine]
    repo = Path(cfg['repo']).resolve()
    env = os.environ.copy()
    env['PYTHONPATH'] = os.pathsep.join([*(str(repo/path) for path in get_model(engine).installation.source_paths), env.get('PYTHONPATH', '')])
    env['HF_HUB_OFFLINE'] = '1' if cfg.get('offline', True) else '0'
    env['TRANSFORMERS_OFFLINE'] = env['HF_HUB_OFFLINE']
    if cfg.get('hf_cache'):
        env['HF_HUB_CACHE'] = str(cfg['hf_cache'])
    env.update(TOKENIZERS_PARALLELISM='false', PYTHONUNBUFFERED='1')
    env.setdefault('OMP_NUM_THREADS', '4')
    return JsonlWorker([cfg['python'], '-u', Path(__file__).with_name('worker.py'), engine],
                      timeout=cfg.get('timeout', 1800), cwd=str(repo if cwd is None else cwd), env=env, log_path=log_path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--record', type=Path, required=True)
    args = parser.parse_args()
    record = json.loads(args.record.read_text())
    config = json.loads(Path(record['config_path']).read_text())
    engine = record['engine']
    host = ModelHost(engine, config, create_worker(config, engine, record['worker_log']))
    host.instance_id = record['instance_id']
    address = urlsplit(record['url'])
    server = make_server(host, record['token'], ('127.0.0.1', address.port))
    def stop(*_):
        threading.Thread(target=server.shutdown, daemon=True).start()
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    def preload():
        try:
            host.start()
        except Exception:
            stop()
    loading = threading.Thread(target=preload, daemon=True)
    loading.start()
    try:
        server.serve_forever(poll_interval=.1)
    finally:
        host.close()
        loading.join(timeout=35)
        server.server_close()


if __name__ == '__main__':
    main()
