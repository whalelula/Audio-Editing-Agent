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
from speech_agent.models.environment import worker_environment


def create_worker(config, engine, log_path):
    cfg = config[engine]
    repo = Path(cfg['repo']).resolve()
    env = worker_environment(config, engine)
    return JsonlWorker([cfg['python'], '-u', Path(__file__).with_name('worker.py'), engine],
                      timeout=cfg.get('timeout', 1800), cwd=str(repo), env=env, log_path=log_path)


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
    if 'lease_pipe' in record:
        def watch_lease():
            with os.fdopen(record['lease_pipe'], 'rb') as lease:
                lease.read(1)
            stop()
        threading.Thread(target=watch_lease, daemon=True).start()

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
