"""Authenticated HTTP transport over an explicit tool endpoint."""
from contextlib import contextmanager
import hmac
import secrets
import socket
import threading
import time
from typing import Protocol
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel, ConfigDict

class ToolEndpoint(Protocol):
    @property
    def tool_catalog(self) -> dict: ...
    def call(self, name, arguments, *, root_id=None, generation=None, agent_id=None) -> dict: ...
    def cancel(self): ...
    def safe_error(self, exc) -> str: ...

class ToolRequest(BaseModel):
    model_config=ConfigDict(extra='forbid')
    arguments: dict
    root_id: str | None = None
    generation: int | None = None
    agent_id: str | None = None


def create_app(service: ToolEndpoint, token: str) -> FastAPI:
    if not token:
        raise ValueError('Backend requires a nonempty capability token')
    app=FastAPI(title='Speech Editing Agent V1',docs_url=None,redoc_url=None,openapi_url=None)

    def authorize(value):
        if not value or not hmac.compare_digest(value,f'Bearer {token}'):
            raise HTTPException(status_code=401,detail='Unauthorized')

    @app.get('/health')
    def health():
        return {'status':'ok'}

    @app.get('/tools')
    def catalog(authorization: str | None = Header(default=None)):
        authorize(authorization)
        return list(service.tool_catalog.values())

    @app.post('/tools/{name}')
    def invoke(name: str,body: ToolRequest,authorization: str | None = Header(default=None)):
        authorize(authorization)
        try:
            return service.call(name, body.arguments, root_id=body.root_id,
                                generation=body.generation, agent_id=body.agent_id)
        except (ValueError,KeyError,TypeError) as exc:
            raise HTTPException(status_code=400,detail=service.safe_error(exc)) from None
        except Exception as exc:
            raise HTTPException(status_code=500,detail=service.safe_error(exc)) from None
    return app


@contextmanager
def backend(service):
    import uvicorn
    token=secrets.token_urlsafe(32)
    sock=socket.socket(socket.AF_INET,socket.SOCK_STREAM)
    sock.bind(('127.0.0.1',0))
    sock.listen(128)
    port=sock.getsockname()[1]
    server=uvicorn.Server(uvicorn.Config(create_app(service,token),log_level='warning',access_log=False))
    thread=threading.Thread(target=server.run,kwargs={'sockets':[sock]},daemon=True)
    thread.start()
    deadline=time.monotonic()+10
    try:
        while not server.started:
            if not thread.is_alive() or time.monotonic()>deadline:
                raise RuntimeError('Local audio service did not start')
            time.sleep(.02)
        yield f'http://127.0.0.1:{port}',token
    finally:
        # Cancellation must precede joining the server: a request may currently
        # hold the model worker's request lock for a long GPU inference.
        service.cancel()
        server.should_exit=True
        thread.join(timeout=10)
        sock.close()
