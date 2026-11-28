"""AML job WebSocket SSH transport using the existing Submitter dependencies."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import select
import subprocess
import sys
import threading
import time
from urllib.parse import urlsplit


def proxy_url(endpoint):
    parsed=urlsplit(endpoint)
    if parsed.scheme!='wss' or not parsed.hostname or parsed.username or parsed.password or parsed.fragment or parsed.query:
        raise ValueError('Expected a secure Azure job ProxyEndpoint without credentials')
    return endpoint.rstrip('/')+'/nbip/v1.0/ws-tcp'


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--node-index',type=int,required=True);args=parser.parse_args()
    if os.environ.get('AZCOPY_AUTO_LOGIN_TYPE')!='AZCLI':raise ValueError('Proxy must run through azure_run.py --mode gpu')
    cfg=json.loads(args.config.read_text());nodes=[n for n in cfg['nodes'] if n['node_index']==args.node_index]
    if len(nodes)!=1:raise ValueError('Unknown Azure node')
    url=proxy_url(nodes[0]['proxy_endpoint'])
    token=subprocess.run(['az','account','get-access-token','--scope','https://management.core.windows.net/.default','--output','json'],capture_output=True,text=True)
    if token.returncode:raise RuntimeError('Azure SSH authentication unavailable; check the configured shared login')
    bearer=json.loads(token.stdout)['accessToken']
    import websocket
    ws=websocket.create_connection(url,header=['Authorization: Bearer '+bearer],timeout=30,
                                   enable_multithread=True,suppress_origin=True)
    connected_at = time.monotonic()
    del bearer,token
    ws.settimeout(None)
    done = threading.Event()
    end_lock = threading.Lock()
    failed = False

    def record_end(source, *, error=None, close_payload=None):
        nonlocal failed
        with end_lock:
            if done.is_set():
                return
            failed = error is not None
            has_code = close_payload is not None and len(close_payload) >= 2
            entry = {
                'event': 'azure_ssh_proxy_disconnected',
                'time': time.time(),
                'node_index': args.node_index,
                'connected_seconds': round(time.monotonic() - connected_at, 3),
                'source': source,
                'error_type': type(error).__name__ if error is not None else None,
                'error_message': str(error) if error is not None else None,
                'close_code': int.from_bytes(close_payload[:2], 'big') if has_code else None,
                'close_reason': close_payload[2:].decode('utf-8', errors='replace') if has_code else None,
            }
            print(json.dumps(entry, ensure_ascii=True), file=sys.stderr, flush=True)
            done.set()

    def receive():
        try:
            while not done.is_set():
                source = 'websocket_receive'
                opcode, block = ws.recv_data()
                if opcode == websocket.ABNF.OPCODE_CLOSE:
                    record_end('peer_close', close_payload=block)
                    return
                if opcode != websocket.ABNF.OPCODE_BINARY:
                    raise ValueError('Azure SSH proxy sent a non-binary frame')
                source = 'ssh_stdout'
                while block:
                    written = os.write(1, block)
                    block = block[written:]
        except Exception as exc:
            record_end(source, error=exc)

    reader = threading.Thread(target=receive, daemon=True)
    reader.start()
    try:
        while not done.is_set():
            source = 'ssh_stdin'
            ready, _, _ = select.select([0], [], [], .2)
            if ready:
                block = os.read(0, 4096)
                if not block:
                    record_end('ssh_stdin_eof')
                    break
                source = 'websocket_send'
                ws.send_binary(block)
    except Exception as exc:
        record_end(source, error=exc)
    finally:
        done.set()
        # The reader owns incoming frames; a second receive during close can deadlock.
        ws.close(timeout=0)
        reader.join(timeout=5)
    if failed:
        raise SystemExit(1)


if __name__=='__main__':
    try:main()
    except Exception as exc:
        print(str(exc),file=sys.stderr);raise SystemExit(1)
