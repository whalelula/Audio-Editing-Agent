"""Fixed-upstream streaming relay, derived from the verified DeepSeek probe."""
from __future__ import annotations
import argparse
import http.client
import json
from pathlib import Path
import select
import signal
import socket
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HOP_HEADERS={'connection','keep-alive','proxy-authenticate','proxy-authorization','te','trailer','transfer-encoding','upgrade'}
ROUTES={('GET','/models'):'/models',('GET','/v1/models'):'/models',
        ('POST','/chat/completions'):'/chat/completions',('POST','/v1/chat/completions'):'/chat/completions',
        ('POST','/anthropic/v1/messages'):'/anthropic/v1/messages'}


class Handler(BaseHTTPRequestHandler):
    protocol_version='HTTP/1.1'
    def log_message(self,*args):pass

    def reply(self,status,value):
        body=json.dumps(value).encode()
        self.send_response(status);self.send_header('Content-Type','application/json')
        self.send_header('Content-Length',str(len(body)));self.send_header('Connection','close')
        self.end_headers();self.close_connection=True
        self.wfile.write(body)

    def route(self):
        cfg=self.server.config
        self.connection.settimeout(cfg['timeout_seconds'])
        if self.command=='GET' and self.path=='/health':
            return self.reply(200,{'ready':True,'instance_id':self.server.instance_id,'model':cfg['model'],
                                   'deployment_id':cfg.get('deployment_id'),'code_snapshot_id':cfg.get('code_snapshot_id'),
                                   'max_concurrent_requests':cfg['max_concurrent_requests']})
        route=ROUTES.get((self.command,self.path))
        if route is None:return self.reply(404,{'error':'route not allowed'})
        if self.headers.get('Transfer-Encoding'):return self.reply(400,{'error':'Content-Length required'})
        try:length=int(self.headers.get('Content-Length','0'))
        except ValueError:return self.reply(400,{'error':'invalid Content-Length'})
        if not 0<=length<=cfg['max_body_bytes']:return self.reply(413,{'error':'request too large'})
        body=self.rfile.read(length)
        if len(body)!=length:return
        if self.command=='POST':
            try:
                payload=json.loads(body)
                if payload['model']!=cfg['model']:raise ValueError('model differs')
            except (ValueError,KeyError,TypeError):return self.reply(400,{'error':'Use the configured DeepSeek model'})
        with self.server.request_slots:
            upstream=self.server.connection_factory('api.deepseek.com',443,timeout=cfg['timeout_seconds'])
            excluded=HOP_HEADERS|{'host','content-length','accept-encoding'}
            excluded|={x.strip().lower() for x in self.headers.get('Connection','').split(',')}
            headers={k:v for k,v in self.headers.items() if k.lower() not in excluded}
            headers['Accept-Encoding']='identity'
            finished=threading.Event();response=None;started_response=False
            request_id=uuid.uuid4().hex;start=time.monotonic();status=None;outcome='completed'
            try:
                upstream.request(self.command,route,body=body,headers=headers)
                sock=upstream.sock
                def watch_disconnect():
                    while not finished.wait(.05):
                        try:
                            readable,_,_=select.select([self.connection],[],[],0)
                            if readable and self.connection.recv(1,socket.MSG_PEEK)==b'':
                                sock.shutdown(socket.SHUT_RDWR);return
                        except OSError:return
                threading.Thread(target=watch_disconnect,daemon=True).start()
                response=upstream.getresponse();status=response.status
                self.send_response_only(status,response.reason)
                excluded=HOP_HEADERS|{x.strip().lower() for x in response.getheader('Connection','').split(',')}
                for key,value in response.getheaders():
                    if key.lower() not in excluded:self.send_header(key,value)
                self.send_header('X-Relay-Request-Id',request_id)
                self.send_header('Connection','close');self.end_headers()
                self.close_connection=True;started_response=True
                while chunk:=response.read1(16384):
                    self.wfile.write(chunk);self.wfile.flush()
            except (OSError,http.client.HTTPException):
                outcome='connection_ended'
                if not started_response:
                    try:self.reply(502,{'error':'upstream connection failed'})
                    except OSError:pass
            finally:
                finished.set()
                if response is not None:response.close()
                upstream.close()
                print(json.dumps({'event':'relay_request','request_id':request_id,'instance_id':self.server.instance_id,
                    'path':route,'status':status,'outcome':outcome,'seconds':round(time.monotonic()-start,3)}),flush=True)

    do_GET=route
    do_POST=route


def make_server(config, *, connection_factory=http.client.HTTPSConnection):
    if config.get('upstream')!='https://api.deepseek.com':
        raise ValueError('DeepSeek relay requires the fixed upstream')
    limit=config['max_concurrent_requests']
    if type(limit) is not int or limit<1:
        raise ValueError('DeepSeek max_concurrent_requests must be a positive integer')
    server=ThreadingHTTPServer(('127.0.0.1',config['port']),Handler)
    server.request_slots=threading.BoundedSemaphore(limit)
    server.daemon_threads=True;server.config=config;server.connection_factory=connection_factory
    server.instance_id=uuid.uuid4().hex
    return server


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--config',type=Path,required=True)
    args=parser.parse_args();deployment=json.loads(args.config.read_text())
    config=dict(deployment['deepseek'],deployment_id=deployment['deployment_id'],code_snapshot_id=deployment['code_snapshot_id'])
    server=make_server(config)
    def stop(*_):threading.Thread(target=server.shutdown,daemon=True).start()
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    try:server.serve_forever(poll_interval=.2)
    finally:server.server_close()


if __name__=='__main__':main()
