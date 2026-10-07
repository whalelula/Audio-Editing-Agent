"""Deterministic official Messages wire fixture; no model or native services mocked."""
import json


def response_bytes(response, number=1, input_tokens=10):
    calls = [response] if isinstance(response, tuple) else response if isinstance(response, list) else []
    blocks = ([{'type': 'tool_use', 'id': f'call-{number}-{i}', 'name': name, 'input': args}
               for i, (name, args) in enumerate(calls)] if calls else [{'type': 'text', 'text': response}])
    events = [{'type': 'message_start', 'message': {'id': f'msg-{number}', 'type': 'message', 'role': 'assistant',
        'model': 'deepseek-flash', 'content': [], 'stop_reason': None, 'stop_sequence': None,
        'usage': {'input_tokens': input_tokens, 'output_tokens': 0}}}]
    for i, block in enumerate(blocks):
        events += [{'type': 'content_block_start', 'index': i, 'content_block': block},
                   {'type': 'content_block_stop', 'index': i}]
    events += [{'type': 'message_delta', 'delta': {'stop_reason': 'tool_use' if calls else 'end_turn', 'stop_sequence': None},
                'usage': {'output_tokens': 10}}, {'type': 'message_stop'}]
    return ''.join('event: '+e['type']+'\ndata: '+json.dumps(e)+'\n\n' for e in events).encode()


def readable(body):
    """Normalize wire blocks for existing capability assertions only."""
    messages = [{'role': 'system', 'content': str(body.get('system', ''))}]
    for m in body['messages']:
        content = m['content']
        if isinstance(content, str):
            messages.append(m)
            continue
        text = '\n'.join(b.get('text', '') for b in content if b['type'] == 'text')
        if text: messages.append({'role': m['role'], 'content': text})
        for b in content:
            if b['type'] == 'tool_result': messages.append({'role': 'tool', 'content': b['content'] if isinstance(b['content'], str) else ''.join(x.get('text', '') for x in b['content'])})
    return {**body, 'messages': messages, 'tools': [{'function': {'name': t['name'], 'description': t.get('description', ''), 'parameters': t['input_schema']}} for t in body.get('tools', [])]}
