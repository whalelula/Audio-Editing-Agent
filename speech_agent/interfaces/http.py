"""Authenticated HTTP transport over an explicit tool endpoint."""
from contextlib import contextmanager
import hmac
import secrets
import socket
import threading
import time
from typing import Literal, Protocol
from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel, ConfigDict, Field

class ToolEndpoint(Protocol):
    @property
    def tool_catalog(self) -> dict: ...
    def call(self, name, arguments, *, root_id=None, generation=None, agent_id=None, call_id=None) -> dict: ...
    def worker(self, operation, **arguments): ...
    def cancel(self): ...
    def safe_error(self, exc) -> str: ...

class ToolRequest(BaseModel):
    model_config=ConfigDict(extra='forbid')
    arguments: dict
    root_id: str | None = None
    generation: int | None = None
    agent_id: str | None = None
    call_id: str | None = None


class WorkerIdentity(BaseModel):
    model_config = ConfigDict(extra='forbid')
    root_id: str
    generation: int
    agent_id: str
    call_id: str


class WorkerOpen(WorkerIdentity):
    input_ids: list[str]
    transcript_input_ids: list[str] = Field(default_factory=list)
    task: str = Field(min_length=1)
    require_listener: bool = False
    constraints: list[str]
    acceptance_criteria: list[str] = Field(default_factory=list)


class WorkerAudio(WorkerIdentity):
    sample_id: str


class AudioSelection(BaseModel):
    model_config = ConfigDict(extra='forbid')
    sample_id: str
    start_seconds: float | None = None
    end_seconds: float | None = None


class WorkerMedia(WorkerIdentity):
    selections: list[AudioSelection] = Field(min_length=1, max_length=3)


class WorkerReview(WorkerAudio):
    phase: Literal['standalone', 'pre', 'post'] = 'standalone'
    action: dict | None = None
    start_seconds: float | None = Field(default=None, ge=0)
    end_seconds: float | None = Field(default=None, gt=0)
    reference_sample_id: str | None = None
    question: str = Field(min_length=1)
    criteria: list[str] = Field(default_factory=list)


class WorkerClose(WorkerIdentity):
    status: Literal['success', 'failure', 'incomplete']
    artifact_ids: list[str]
    conclusion: str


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

    @contextmanager
    def backend_errors():
        try:
            yield
        except (ValueError, KeyError, TypeError) as exc:
            raise HTTPException(status_code=400, detail=service.safe_error(exc)) from None
        except Exception as exc:
            raise HTTPException(status_code=500, detail=service.safe_error(exc)) from None

    @app.post('/tools/{name}')
    def invoke(name: str, body: ToolRequest, authorization: str | None = Header(default=None)):
        authorize(authorization)
        with backend_errors():
            return service.call(name, **body.model_dump(exclude_none=True))

    def worker(operation, body, authorization):
        authorize(authorization)
        with backend_errors():
            return service.worker(operation, **body.model_dump())

    @app.post('/worker/open')
    def open_worker(body: WorkerOpen, authorization: str | None = Header(default=None)):
        return worker('open', body, authorization)

    @app.post('/worker/audio')
    def worker_audio(body: WorkerAudio | WorkerMedia, authorization: str | None = Header(default=None)):
        if isinstance(body, WorkerMedia):
            import json
            data, regions = worker('media', body, authorization)
            return Response(data, media_type='audio/wav', headers={'X-Audio-Regions': json.dumps(regions)})
        return Response(worker('audio', body, authorization), media_type='audio/wav')

    @app.post('/worker/review')
    def worker_review(body: WorkerReview, authorization: str | None = Header(default=None)):
        return worker('review', body, authorization)

    @app.post('/worker/close')
    def close_worker(body: WorkerClose, authorization: str | None = Header(default=None)):
        return worker('close', body, authorization)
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
