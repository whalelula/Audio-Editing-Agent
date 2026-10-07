"""Single-audio text/JSON transports; no project state or provider fallback."""
from __future__ import annotations
import base64
import json
import os
from pathlib import Path
import threading
from contextlib import contextmanager

import httpx

from speech_agent.perception.errors import PerceptionError
from speech_agent.perception.config import resolve_qwen
from speech_agent.models.errors import redact_secrets

_ENV_LOCK=threading.RLock()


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

    def text(self,path,prompt):
        from qwen_mm_plugins_api.omni.perceive_media import handle
        with self.settings():
            blocks=handle({**self.credentials(),'file_path':str(path),'media_type':'audio',
                           'prompt':prompt,'max_tokens':self.config['max_tokens']})
        text='\n'.join(str(b.get('text','')) for b in blocks if b.get('type')=='text').strip()
        if not text or any(str(b.get('text','')).lstrip().lower().startswith('error:') for b in blocks):
            raise PerceptionError(redact_secrets(text or 'Official Qwen plugin returned no text',{'qwen':self.config}))
        return text

    def json(self,path,prompt):
        from shared.api_omni import call_omni_json,omni_audio_part
        with self.settings():
            return call_omni_json(**self.credentials(),messages=[{'role':'user','content':[
                omni_audio_part(str(path)),{'type':'text','text':prompt}]}],
                max_tokens=self.config['max_tokens'],temperature=0.0,max_retries=self.config['max_retries'])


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
        data=base64.b64encode(Path(path).read_bytes()).decode('ascii')
        return self._request([{'role':'user','content':[
            {'type':'text','text':prompt},
            {'type':'audio_url','audio_url':{'url':'data:audio/wav;base64,'+data}}]}],temperature)

    def text(self,path,prompt):return self._audio_request(path,prompt,.7)

    def json(self,path,prompt):
        # Network and truncation errors never start a repair or another audio request.
        text=self._audio_request(path,prompt,0.0)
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
