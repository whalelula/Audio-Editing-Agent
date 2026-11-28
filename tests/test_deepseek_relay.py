import http.client
import json
import threading
import time
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import httpx
import pytest


def test_relay_preserves_tools_streaming_and_error_status(tmp_path):
    from deployment.services.deepseek_relay import make_server
    received=[]
    class Upstream(BaseHTTPRequestHandler):
        def log_message(self,*args):pass
        def do_POST(self):
            body=self.rfile.read(int(self.headers['Content-Length']));received.append((self.path,json.loads(body)))
            if json.loads(body).get('stream'):
                self.send_response(200);self.send_header('Content-Type','text/event-stream');self.end_headers()
                self.wfile.write(b'data: first\n\n');self.wfile.flush();time.sleep(.4)
                self.wfile.write(b'data: second\n\n');self.wfile.flush()
            else:
                self.send_response(429);self.end_headers();self.wfile.write(b'{"error":"rate limit"}')
    upstream=ThreadingHTTPServer(('127.0.0.1',0),Upstream)
    ut=threading.Thread(target=upstream.serve_forever,daemon=True);ut.start()
    server=make_server({'port':0,'upstream':'https://api.deepseek.com','model':'deepseek-flash',
                        'timeout_seconds':5,'max_body_bytes':1024*1024,'max_concurrent_requests':5},
                        connection_factory=lambda *a,**k:http.client.HTTPConnection('127.0.0.1',upstream.server_port,timeout=5))
    st=threading.Thread(target=server.serve_forever,daemon=True);st.start()
    try:
        url=f'http://127.0.0.1:{server.server_port}'
        payload={'model':'deepseek-flash','messages':[{'role':'user','content':'test'}],
                 'tools':[{'name':'fixture','input_schema':{'type':'object'}}],'stream':True}
        with httpx.Client(trust_env=False) as client:
            start=time.monotonic()
            with client.stream('POST',url+'/anthropic/v1/messages',json=payload) as response:
                chunks=[]
                for line in response.iter_lines():
                    if line:
                        chunks.append(line)
                        if len(chunks)==1:assert time.monotonic()-start<.35
                assert chunks==['data: first','data: second']
            assert received[0]==('/anthropic/v1/messages',payload)
            response=client.post(url+'/v1/chat/completions',json={'model':'deepseek-flash'})
            assert response.status_code==429 and response.json()=={'error':'rate limit'}
            assert received[-1][0]=='/chat/completions'
            assert client.post(url+'/v1/chat/completions',json={'model':'wrong'}).status_code==400
            assert client.get(url+'/http://example.com').status_code==404
    finally:
        server.shutdown();server.server_close();st.join()
        upstream.shutdown();upstream.server_close();ut.join()


def test_upstream_cannot_be_changed():
    from deployment.services.deepseek_relay import make_server
    with pytest.raises(ValueError,match='fixed'):
        make_server({'upstream':'https://example.com','port':0})


@pytest.mark.parametrize(('limit','finish'),[(5,'complete'),(1,'complete'),(5,'disconnect'),(1,'error')])
def test_relay_bounds_the_entire_response_and_releases_slots(limit,finish):
    import concurrent.futures
    import select
    import socket
    from deployment.services.deepseek_relay import make_server
    releases=[threading.Event() for _ in range(limit+1)]
    started=[threading.Event() for _ in range(limit+1)]
    disconnect=threading.Event()
    entries=[]
    class Upstream(BaseHTTPRequestHandler):
        def log_message(self,*args):pass
        def do_POST(self):
            body=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            index=body['index'];entries.append(index)
            self.send_response(503 if finish=='error' and index==0 else 200)
            self.send_header('Content-Type','text/event-stream');self.end_headers()
            self.wfile.write(b'data: start\n\n');self.wfile.flush()
            while not releases[index].wait(.01):
                readable,_,_=select.select([self.connection],[],[],0)
                if readable and self.connection.recv(1,socket.MSG_PEEK)==b'':return
            self.wfile.write(b'data: end\n\n');self.wfile.flush()
    upstream=ThreadingHTTPServer(('127.0.0.1',0),Upstream)
    upstream.daemon_threads=True
    ut=threading.Thread(target=upstream.serve_forever,daemon=True);ut.start()
    server=make_server({'port':0,'upstream':'https://api.deepseek.com','model':'deepseek-flash',
                        'timeout_seconds':5,'max_body_bytes':1024*1024,'max_concurrent_requests':limit},
                        connection_factory=lambda *a,**k:http.client.HTTPConnection('127.0.0.1',upstream.server_port,timeout=5))
    st=threading.Thread(target=server.serve_forever,daemon=True);st.start()
    def request(index):
        connection=http.client.HTTPConnection('127.0.0.1',server.server_port,timeout=5)
        try:
            connection.request('POST','/v1/chat/completions',json.dumps({'model':'deepseek-flash','index':index}))
            response=connection.getresponse()
            try:
                assert response.readline()==b'data: start\n'
                started[index].set()
                if finish=='disconnect' and index==0:
                    assert disconnect.wait(5)
                else:
                    assert response.read()==b'\ndata: end\n\n'
                return response.status
            finally:response.close()
        finally:connection.close()
    pool=concurrent.futures.ThreadPoolExecutor(max_workers=limit+1)
    try:
        futures=[pool.submit(request,i) for i in range(limit)]
        assert all(event.wait(5) for event in started[:limit])
        queued=pool.submit(request,limit)
        assert not started[limit].wait(.2)
        assert sorted(entries)==list(range(limit))
        # Health stays available while every inference slot holds an open stream.
        with httpx.Client(trust_env=False) as client:
            health=client.get(f'http://127.0.0.1:{server.server_port}/health').json()
        assert health['ready'] and health['max_concurrent_requests']==limit
        if finish=='disconnect':disconnect.set()
        else:releases[0].set()
        assert started[limit].wait(5)
        assert len(entries)==limit+1
        for event in releases:event.set()
        statuses=[future.result(timeout=5) for future in futures]+[queued.result(timeout=5)]
        assert statuses==([503]+[200]*limit if finish=='error' else [200]*(limit+1))
    finally:
        disconnect.set()
        for event in releases:event.set()
        pool.shutdown(wait=True)
        server.shutdown();server.server_close();st.join()
        upstream.shutdown();upstream.server_close();ut.join()


@pytest.mark.parametrize('limit',[0,-1,True,1.5])
def test_relay_rejects_invalid_concurrency_configuration(limit):
    from deployment.services.deepseek_relay import make_server
    with pytest.raises(ValueError,match='positive integer'):
        make_server({'port':0,'upstream':'https://api.deepseek.com','max_concurrent_requests':limit})
