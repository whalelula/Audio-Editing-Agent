"""Audio text/JSON transports; no project state or provider fallback."""
from __future__ import annotations
import base64
import json
import os
from pathlib import Path
import threading
from contextlib import contextmanager

import httpx
import soundfile as sf

from speech_agent.perception.errors import PerceptionError
from speech_agent.perception.config import resolve_qwen, siliconflow_audio_url
from speech_agent.models.errors import redact_secrets

_ENV_LOCK=threading.RLock()


def _audio_data_url(path):
    """Declare the actual container while preserving the original file bytes."""
    path = Path(path)
    container = sf.info(str(path)).format
    mime = {
        'WAV': 'audio/wav', 'WAVEX': 'audio/wav', 'RF64': 'audio/wav',
        'FLAC': 'audio/flac', 'OGG': 'audio/ogg', 'MPEG': 'audio/mpeg',
        'AIFF': 'audio/aiff', 'AU': 'audio/basic',
    }.get(container)
    if mime is None:
        raise PerceptionError(f'Unsupported inline audio container: {container}')
    data = base64.b64encode(path.read_bytes()).decode('ascii')
    return {'type': 'audio_url', 'audio_url': {'url': f'data:{mime};base64,' + data}}


def _labeled_audio_content(labeled_paths, prompt, audio_part):
    """Keep each anonymous label adjacent to the exact file it identifies."""
    labeled_paths = tuple(labeled_paths)
    labels = [label for label, _ in labeled_paths]
    if (not labels or any(not isinstance(label, str) or not label for label in labels)
            or len(set(labels)) != len(labels)):
        raise ValueError('Audio files require distinct, nonempty labels')
    content = [{'type': 'text', 'text': prompt}]
    for label, path in labeled_paths:
        content.extend([{'type': 'text', 'text': f'Audio file {label}:'}, audio_part(path)])
    return content


def _call_cloud_omni(*, base_url, api_key, model, messages, max_tokens,
                     temperature, max_retries, extra_body=None, diagnostics=None):
    """Use SiliconFlow without the official plugin's DashScope-only size gate."""
    selected = {'provider': 'cloud', 'audio_content_type': 'audio_url', 'base_url': base_url}
    if not siliconflow_audio_url(selected):
        from shared.api_omni import call_omni
        return call_omni(base_url=base_url, api_key=api_key, model=model, messages=messages,
                         max_tokens=max_tokens, temperature=temperature,
                         max_retries=max_retries, extra_body=extra_body)

    import openai
    from shared.api_omni import EmptyCompletionError, _omni_timeout, _RETRYABLE_STATUS
    from shared.retry import retry_call
    body = {'modalities': ['text'], **(extra_body or {})}
    retryable = (EmptyCompletionError, openai.RateLimitError, openai.APITimeoutError,
                 openai.APIConnectionError, openai.InternalServerError)

    def transient(exc):
        return isinstance(exc, retryable) or (
            isinstance(exc, openai.APIStatusError) and exc.status_code in _RETRYABLE_STATUS)

    # The outer worker retains the operation deadline. One retry policy owns attempts.
    with openai.OpenAI(api_key=api_key, base_url=base_url, timeout=_omni_timeout(),
                       max_retries=0) as client:
        def request():
            parts, usage = [], None
            with client.chat.completions.create(
                    model=model, messages=messages, max_tokens=max_tokens,
                    temperature=temperature, stream=True,
                    stream_options={'include_usage': True}, extra_body=body) as stream:
                if diagnostics is not None:
                    headers=getattr(getattr(stream,'response',None),'headers',{})
                    diagnostics.append({'request_id':headers.get('x-request-id') or headers.get('request-id')})
                for chunk in stream:
                    if chunk.usage is not None:
                        usage = chunk.usage
                    for choice in chunk.choices:
                        if choice.delta.content:
                            parts.append(choice.delta.content)
            text = ''.join(parts)
            if not text.strip():
                raise EmptyCompletionError('omni returned an empty completion')
            return text, usage

        def logged_request():
            try:return request()
            except Exception as exc:
                if diagnostics is not None:
                    headers=getattr(getattr(exc,'response',None),'headers',{})
                    diagnostics.append({'status_code':getattr(exc,'status_code',None),
                        'request_id':headers.get('x-request-id') or headers.get('request-id'),
                        'error_type':type(exc).__name__})
                raise
        return retry_call(logged_request, attempts=max_retries, base_backoff=1.0, mode='exp',
                          cap=60.0, should_retry=transient, on_exhausted='raise')


def _cloud_json(*, messages, **kwargs):
    """Request JSON objects on both the audio call and one text-only syntax repair."""
    from shared.api_omni import extract_json
    body = {'response_format': {'type': 'json_object'}}
    text, _ = _call_cloud_omni(messages=messages, extra_body=body, **kwargs)
    try:
        return extract_json(text)
    except ValueError:
        repair = [
            {'role': 'system', 'content': 'You fix malformed JSON. Output ONLY valid JSON, '
             'preserving the original semantics. Do not add missing information.'},
            {'role': 'user', 'content': 'Fix this into valid JSON, output JSON only:\n' + text},
        ]
        fixed, _ = _call_cloud_omni(messages=repair, extra_body=body,
                             **(kwargs | {'temperature': 0.0}))
        return extract_json(fixed)


class CloudTransport:
    """Keep the official plugin's media, temperature, retries and JSON repair."""
    def __init__(self,config):self.config=config

    def credentials(self):
        variable=self.config['api_key_env'];key=os.environ.get(variable)
        if not key:
            raise PerceptionError(f'Missing {variable}; configure Qwen API credentials before perception')
        return {'model':self.config['model'],'base_url':self.config['base_url'],'api_key':key}

    def check_credentials(self):self.credentials()

    @contextmanager
    def settings(self):
        values={'QWEN_MM_CHAT_TIMEOUT':str(self.config['timeout_seconds'])}
        if 'audio_raw_b64' in self.config:
            values['QWEN_MM_AUDIO_RAW_B64']='1' if self.config['audio_raw_b64'] else '0'
        with _ENV_LOCK:
            previous={key:os.environ.get(key) for key in values};os.environ.update(values)
            try:yield
            finally:
                for key,value in previous.items():
                    if value is None:os.environ.pop(key,None)
                    else:os.environ[key]=value

    def _audio_part(self,path):
        if self.config['audio_content_type']=='input_audio':
            from shared.api_omni import omni_audio_part
            return omni_audio_part(str(path))
        return _audio_data_url(path)

    def text(self,path,prompt):
        if self.config['audio_content_type']=='audio_url':
            try:
                with self.settings():
                    text,_=_call_cloud_omni(**self.credentials(),messages=[{'role':'user','content':[
                        self._audio_part(path),{'type':'text','text':prompt}]}],
                        max_tokens=self.config['max_tokens'],temperature=.7,
                        max_retries=self.config['max_retries'])
            except Exception as exc:
                message=f'{type(exc).__name__}: {exc}'
                raise PerceptionError(redact_secrets(message,{'qwen':self.config})) from exc
            if not isinstance(text,str) or not text.strip():
                raise PerceptionError('Cloud Qwen returned no text')
            return text.strip()
        from qwen_mm_plugins_api.omni.perceive_media import handle
        with self.settings():
            blocks=handle({**self.credentials(),'file_path':str(path),'media_type':'audio',
                           'prompt':prompt,'max_tokens':self.config['max_tokens']})
        text='\n'.join(str(b.get('text','')) for b in blocks if b.get('type')=='text').strip()
        if not text or any(str(b.get('text','')).lstrip().lower().startswith('error:') for b in blocks):
            raise PerceptionError(redact_secrets(text or 'Official Qwen plugin returned no text',{'qwen':self.config}))
        return text

    def json(self,path,prompt):
        with self.settings():
            return _cloud_json(**self.credentials(),messages=[{'role':'user','content':[
                self._audio_part(path),{'type':'text','text':prompt}]}],
                max_tokens=self.config['max_tokens'],temperature=0.0,max_retries=self.config['max_retries'])


    def json_audio_files(self, labeled_paths, prompt):
        self.last_diagnostics=[]
        with self.settings():
            content = _labeled_audio_content(labeled_paths, prompt, self._audio_part)
            self.last_diagnostics.append({'files':len(tuple(labeled_paths)),
                'prompt_chars':len(prompt),'payload_chars':len(json.dumps(content))})
            return _cloud_json(**self.credentials(),messages=[{'role':'user','content':content}],
                max_tokens=self.config['max_tokens'],temperature=0.0,max_retries=self.config['max_retries'],
                diagnostics=self.last_diagnostics)


class RemoteTransport:
    """The deployed Thinker protocol: audio_url, nonstreaming text, no API key."""
    def __init__(self,config,*,transport=None):
        self.config=config
        self._transport=transport  # Test-only injection, never a configuration field.

    def check_credentials(self):pass

    def _request(self,messages,temperature):
        payload={'model':self.config['model'],'messages':messages,'stream':False,
                 'max_tokens':self.config['max_tokens'],'temperature':temperature}
        try:
            with httpx.Client(trust_env=False,timeout=self.config['timeout_seconds'],transport=self._transport) as client:
                response=client.post(self.config['base_url'].rstrip('/')+'/chat/completions',json=payload)
                if response.is_error:
                    raise PerceptionError(f'Remote Qwen HTTP {response.status_code}: {response.text[:2000]}')
                data=response.json()
            choice=data['choices'][0]
            if choice.get('finish_reason')!='stop':
                raise PerceptionError(f'Remote Qwen incomplete response: finish_reason={choice.get("finish_reason")}')
            text=choice['message']['content']
            if not isinstance(text,str) or not text.strip():
                raise PerceptionError('Remote Qwen returned no text')
            return text.strip()
        except PerceptionError:
            raise
        except (httpx.HTTPError,ValueError,KeyError,IndexError,TypeError) as exc:
            raise PerceptionError(f'Remote Qwen request/response failed: {type(exc).__name__}: {exc}') from exc

    def _audio_request(self,path,prompt,temperature):
        return self._request([{'role':'user','content':[
            {'type':'text','text':prompt}, self._audio_part(path)]}],temperature)

    @staticmethod
    def _audio_part(path):
        return _audio_data_url(path)

    def text(self,path,prompt):return self._audio_request(path,prompt,.7)

    def json(self,path,prompt):
        # Network and truncation errors never start a repair or another audio request.
        text=self._audio_request(path,prompt,0.0)
        return self._parse_json(text)

    def json_audio_files(self, labeled_paths, prompt):
        content = _labeled_audio_content(labeled_paths, prompt, self._audio_part)
        text = self._request([{'role':'user','content':content}],0.0)
        return self._parse_json(text)

    def _parse_json(self,text):
        from shared.api_omni import extract_json
        try:return extract_json(text)
        except ValueError:
            fixed=self._request([
                {'role':'system','content':'You fix malformed JSON. Output ONLY valid JSON, preserving the original semantics. Do not add missing information.'},
                {'role':'user','content':'Fix this into valid JSON, output JSON only:\n'+text}],0.0)
            return extract_json(fixed)

    def check_connection(self):
        try:
            with httpx.Client(trust_env=False,timeout=5,transport=self._transport) as client:
                response=client.get(self.config['base_url'].rstrip('/')+'/models')
                response.raise_for_status()
                models=response.json()['data']
            if self.config['model'] not in {item['id'] for item in models}:
                raise PerceptionError(f'Remote Qwen model {self.config["model"]} is not advertised by /models')
            return {'provider':'remote','base_url':self.config['base_url'],'model':self.config['model'],'ready':True}
        except PerceptionError:raise
        except (httpx.HTTPError,ValueError,KeyError,TypeError) as exc:
            raise PerceptionError(f'Remote Qwen unavailable at {self.config["base_url"]}; check the independently managed SSH tunnel: {exc}') from exc


def create_transport(selected):
    return RemoteTransport(selected) if selected['provider']=='remote' else CloudTransport(selected)


def check_qwen_connection(config):
    selected=resolve_qwen(config)
    if selected['provider']=='remote':return RemoteTransport(selected).check_connection()
    return {'provider':'cloud','model':selected['model'],'base_url':selected['base_url'],'ready':None}
