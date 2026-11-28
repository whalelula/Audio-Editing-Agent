"""Audio and structured-output requests to the deployed Qwen service."""
from __future__ import annotations
import base64
import json
from pathlib import Path
import re

import httpx

from speech_agent.perception.errors import PerceptionError
from speech_agent.perception.config import resolve_qwen
from speech_agent.perception.regions import wav_bytes


def _decode_json(text):
    fenced = re.search(r'```(?:json)?\s*(.*?)```', text, re.DOTALL | re.IGNORECASE)
    if fenced:
        text = fenced.group(1)
    starts = [index for bracket in '{[' if (index := text.find(bracket)) >= 0]
    offset = min(starts) if starts else 0
    return json.JSONDecoder().raw_decode(text[offset:].lstrip())[0]


class RemoteTransport:
    """The deployed Thinker protocol: audio_url, nonstreaming text, no API key."""
    def __init__(self,config,*,transport=None):
        self.config=config
        self._transport=transport  # Test-only injection, never a configuration field.

    def _request(self,messages,temperature,*,response_format=None):
        payload={'model':self.config['model'],'messages':messages,'stream':False,
                 'max_tokens':self.config['max_tokens'],'temperature':temperature}
        if response_format is not None:
            payload['response_format'] = response_format
        try:
            with httpx.Client(trust_env=False,timeout=self.config['timeout_seconds'],transport=self._transport) as client:
                response=client.post(self.config['base_url'].rstrip('/')+'/chat/completions',json=payload)
                if response.is_error:
                    raise PerceptionError(f'Remote Qwen HTTP {response.status_code}: {response.text[:2000]}')
                data=response.json()
            choice=data['choices'][0]
            if choice.get('finish_reason')!='stop':
                raise PerceptionError(f'Remote Qwen incomplete response: finish_reason={choice.get("finish_reason")}')
            if choice['message'].get('tool_calls'):
                raise PerceptionError('Remote Qwen returned unexpected tool calls')
            text=choice['message']['content']
            if not isinstance(text,str) or not text.strip():
                raise PerceptionError('Remote Qwen returned no text')
            return text.strip()
        except PerceptionError:
            raise
        except (httpx.HTTPError,ValueError,KeyError,IndexError,TypeError) as exc:
            raise PerceptionError(f'Remote Qwen request/response failed: {type(exc).__name__}: {exc}') from exc

    def audio_json_once(self, system, context, audio_paths, schema):
        content = [{'type': 'text', 'text': json.dumps(context, ensure_ascii=False)}]
        for role, path in audio_paths.items():
            data = base64.b64encode(wav_bytes(path)).decode('ascii')
            content.extend([
                {'type': 'text', 'text': f'Audio: {role}'},
                {'type': 'audio_url', 'audio_url': {'url': 'data:audio/wav;base64,' + data}},
            ])
        reply = self._request([
            {'role': 'system', 'content': system},
            {'role': 'user', 'content': content},
        ], self.config['temperature'], response_format={'type': 'json_schema', 'json_schema': {
            'name': 'listener_' + context['phase'], 'strict': True, 'schema': schema,
        }})
        fenced = re.fullmatch(r'```(?:json)?\s*(.*?)\s*```', reply, re.DOTALL | re.IGNORECASE)
        return json.loads(fenced.group(1) if fenced else reply)

    def _audio_request(self,path,prompt,temperature):
        data=base64.b64encode(Path(path).read_bytes()).decode('ascii')
        return self._request([{'role':'user','content':[
            {'type':'text','text':prompt},
            {'type':'audio_url','audio_url':{'url':'data:audio/wav;base64,'+data}}]}],temperature)

    def text(self,path,prompt):return self._audio_request(path,prompt,self.config['text_temperature'])

    def json(self,path,prompt):
        # Network and truncation errors never start a repair or another audio request.
        text=self._audio_request(path,prompt,self.config['temperature'])
        try:return _decode_json(text)
        except ValueError:
            fixed=self._request([
                {'role':'system','content':'You fix malformed JSON. Output ONLY valid JSON, preserving the original semantics. Do not add missing information.'},
                {'role':'user','content':'Fix this into valid JSON, output JSON only:\n'+text}],self.config['temperature'])
            return _decode_json(fixed)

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


def check_qwen_connection(config):
    return RemoteTransport(resolve_qwen(config)).check_connection()
