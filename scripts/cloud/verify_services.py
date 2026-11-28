"""Real deployed-service verification. Never starts local models or cancels the job."""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import sys
import threading
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
MODELS=('sam','auk','stable_audio','ace_step')


def check_result(name,item,config):
    from speech_agent.models.artifacts import PROTOCOL
    from speech_agent.models.artifact_client import remote_connection
    import numpy as np
    import soundfile as sf
    result=item['result'];meta=result['metadata'];service,_=remote_connection(config,name)
    transfer=meta['transfer']
    if (meta['service']['instance_id']!=service['instance_id'] or transfer['protocol_version']!=PROTOCOL
            or not transfer['complete'] or transfer['request_id']!=meta['service']['request_id']):
        raise ValueError('Result does not identify this remote service request')
    for artifact in transfer['artifacts']:
        local=Path(artifact['local_path'])
        if not local.is_file() or str(local)==artifact['remote_path']:raise ValueError('Artifact was not transferred to the client')
        if local.suffix.lower()=='.wav':
            wave,rate=sf.read(local,dtype='float32')
            if not wave.size or not np.isfinite(wave).all():raise ValueError('Invalid candidate/output audio')
    if name!='sam' and not meta.get('pe'):raise ValueError('Prompt enhancement evidence is missing')
    if name=='auk' and (not item.get('transcript') or meta.get('asr_backend',{}).get('provider')!='remote'):
        raise ValueError('AuK did not use the remote Qwen transcription')
    return meta['service']['request_id']


def model_case(name,config,source,root):
    from speech_agent.models.clients import EngineManager
    from speech_agent.models.registry import get_model,implementation
    from speech_agent.models.remote import check_service
    root.mkdir(parents=True,exist_ok=False)
    before=check_service(config,name,require_loaded=True)
    start=time.time()
    with EngineManager(config) as manager:
        item=implementation(get_model(name).validation.run)(manager,config,source,root)
    request_id=check_result(name,item,config)
    after=check_service(config,name,require_loaded=True)
    if before['instance_id']!=after['instance_id']:
        raise ValueError('Client exit changed the cloud model service')
    for slot in before['slots']:
        current=after['slots'][slot['slot']]
        if slot['loaded'] and any(slot[key]!=current[key] for key in ('worker_pid','load_count')):
            raise ValueError('A successful request replaced an already loaded worker')
    used=item['result']['metadata']['service']
    current=after['slots'][used['slot']]
    if not current['loaded'] or any(used[key]!=current[key] for key in ('worker_pid','load_count')):
        raise ValueError('Result does not identify its loaded process slot')
    return dict(item,request_ids=[request_id],started_at=start,finished_at=time.time(),before=before,after=after)


def qwen_case(config,source):
    import httpx
    from speech_agent.perception.qwen import QwenPerception
    from speech_agent.perception.transport import RemoteTransport
    class RecordingTransport(httpx.BaseTransport):
        def __init__(self):self.inner=httpx.HTTPTransport(trust_env=False);self.ids=[]
        def handle_request(self,request):
            response=self.inner.handle_request(request);response.read()
            data=json.loads(response.content)
            if data.get('id'):self.ids.append(data['id'])
            return response
        def close(self):self.inner.close()
    recording=RecordingTransport();perception=QwenPerception(config['qwen'])
    perception.transport=RemoteTransport(perception.config,transport=recording)
    transcript=perception.transcribe(source)
    heard=perception.listen(source,'Describe the audible speech and background sounds.')
    review=perception.review(source,'Describe whether the recording is intelligible and state audible limitations.')
    if not transcript or not heard.get('answer') or review['status']=='judge_error' or len(recording.ids)<3:
        raise ValueError('Qwen transcription/listening/review did not all return complete results')
    return dict(request_ids=recording.ids,transcript=transcript,listen=heard,review=review)


def deepseek_case(config):
    import httpx
    from speech_agent.configuration.loader import load_credentials
    load_credentials({'dsh':config['dsh']})
    key=os.environ[config['dsh'].get('api_key_env','DEEPSEEK_API_KEY')]
    base=config['deepseek']['base_url'].rstrip('/');model=config['deepseek']['model'];ids=[]
    payload={'model':model,'messages':[{'role':'user','content':'Reply with the word ready.'}],'max_tokens':128}
    def request_id(response):
        return response.headers.get('x-failover-request-id') or response.headers['x-relay-request-id']
    with httpx.Client(trust_env=False,timeout=600,headers={'Authorization':'Bearer '+key}) as client:
        response=client.post(base+'/chat/completions',json=payload);response.raise_for_status();ordinary=response.json()
        if not ordinary['choices'][0]['message'].get('content'):raise ValueError('Empty DeepSeek response')
        ids.append(request_id(response))
        chunks=[];done=False
        with client.stream('POST',base+'/chat/completions',json={**payload,'stream':True}) as response:
            response.raise_for_status();ids.append(request_id(response))
            for line in response.iter_lines():
                if line=='data: [DONE]':done=True
                elif line.startswith('data: '):chunks.append(json.loads(line[6:]))
        if not done or not any(c.get('choices',[{}])[0].get('delta',{}).get('content') for c in chunks if c.get('choices')):
            raise ValueError('Incomplete DeepSeek stream')
        body={'model':model,'max_tokens':256,'messages':[{'role':'user','content':'Call record_status with status set to ready.'}],
              'tools':[{'name':'record_status','description':'Record a verification status.','input_schema':{'type':'object','properties':{'status':{'type':'string'}},'required':['status']}}],
              'tool_choice':{'type':'auto'}}
        response=client.post(base+'/anthropic/v1/messages',json=body,headers={'x-api-key':key,'anthropic-version':'2023-06-01'})
        response.raise_for_status();tool=response.json();ids.append(request_id(response))
        if not any(b.get('type')=='tool_use' and b.get('name')=='record_status' for b in tool['content']):
            raise ValueError('DeepSeek Anthropic tool call failed')
    return dict(request_ids=ids,ordinary=ordinary,stream=chunks,tool_call=tool)


def cancellation_case(config,source,root):
    from speech_agent.models.remote import RemoteWorker,check_service
    from speech_agent.models.clients import EngineError
    before={name:check_service(config,name,require_loaded=True) for name in MODELS}
    worker=RemoteWorker(config,'sam');failures=[];finished=[]
    root.mkdir(parents=True,exist_ok=False)
    def invoke():
        try:finished.append(worker.request({'op':'separate','source_path':str(source),'output_dir':str(root/'cancelled'),
                                           'description':'speech','seed':0}))
        except EngineError as exc:failures.append(str(exc))
    thread=threading.Thread(target=invoke);thread.start();deadline=time.monotonic()+60
    rid=None
    while time.monotonic()<deadline and thread.is_alive():
        status=check_service(config,'sam')
        if status['busy']:
            if len(status['active_requests'])!=1:raise ValueError('Cancellation check requires one owned request')
            rid=status['active_requests'][0]
            cancelled_slot=next(slot for slot in status['slots'] if slot['active_request']==rid)
            break
        time.sleep(.1)
    if rid is None:raise ValueError('Cancellation test did not observe an active request')
    worker.cancel();thread.join(timeout=60)
    if thread.is_alive() or finished or not failures:raise ValueError('Cancelled request did not stop')
    after={name:check_service(config,name) for name in MODELS}
    for name in MODELS[1:]:
        if (before[name]['instance_id']!=after[name]['instance_id']
                or before[name]['slots']!=after[name]['slots']):
            raise ValueError('Cancellation affected another service: '+name)
    selected=cancelled_slot['slot']
    if after['sam']['slots'][selected]['loaded']:
        raise ValueError('Cancelled process slot is still loaded')
    for slot in status['slots']:
        if slot['slot']!=selected:
            current=after['sam']['slots'][slot['slot']]
            if any(slot[key]!=current[key] for key in ('worker_pid','load_count','loaded')):
                raise ValueError('SAM cancellation affected another slot')
    # A new request uses an available SAM slot; the service instance persists.
    from speech_agent.models.clients import EngineManager
    from speech_agent.models.sam.validation import validate
    output=root/'reload';output.mkdir()
    with EngineManager(config) as manager:item=validate(manager,config,source,output)
    reload_id=check_result('sam',item,config)
    end=check_service(config,'sam',require_loaded=True)
    if end['instance_id']!=before['sam']['instance_id']:
        raise ValueError('SAM recovery replaced the service')
    used=item['result']['metadata']['service']
    current=end['slots'][used['slot']]
    if not current['loaded'] or any(used[key]!=current[key] for key in ('worker_pid','load_count')):
        raise ValueError('SAM recovery result has the wrong process slot')
    if used['slot']==selected and used['worker_pid']==cancelled_slot['worker_pid']:
        raise ValueError('SAM recovery reused the cancelled process')
    return dict(request_ids=[rid,reload_id],cancelled_slot=selected,before=before,
                after_cancel=after,after_reload=end,result=item)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--manifest',type=Path,required=True)
    parser.add_argument('--audio',type=Path,required=True);parser.add_argument('--output-dir',type=Path,required=True)
    args=parser.parse_args();root=args.output_dir.resolve();root.mkdir(parents=True,exist_ok=False)
    manifest=json.loads(args.manifest.read_text())
    from speech_agent.configuration.loader import load_config
    from speech_agent.models.artifacts import remote_mode
    from speech_agent.models.errors import redact_secrets
    from speech_agent.models.lifecycle import private_json
    from deployment.services.manifest import validate_manifest
    validate_manifest(manifest)
    if manifest['status'] not in {'submitted','services_verified'}:raise ValueError('A submitted cloud deployment is required')
    config=load_config(manifest['client_config_path'])
    if not remote_mode(config):raise ValueError('Real cloud verification forbids local model mode')
    source=args.audio.resolve()
    if not source.is_file():raise FileNotFoundError(source)
    initial=(source.stat().st_size,source.stat().st_mtime_ns)
    checks={};results={}
    def case(name,work):
        path=root/(name+'.json')
        report=dict(kind='real',deployment_id=manifest['deployment_id'],passed=False,request_ids=[],started_at=datetime.now(timezone.utc).isoformat())
        try:
            result=work();report.update(result);report['passed']=True;results[name]=result
        except Exception as exc:report['error']=redact_secrets(str(exc),config)
        report['finished_at']=datetime.now(timezone.utc).isoformat();private_json(path,report)
        checks[name]={'passed':report['passed'],'kind':'real','report_path':str(path),'request_ids':report['request_ids']}
        print(json.dumps({'check':name,'passed':report['passed'],'report_path':str(path)}),flush=True)
        return report['passed']
    for name in MODELS:case(name,lambda name=name:model_case(name,config,source,root/name))
    case('qwen',lambda:qwen_case(config,source));case('deepseek',lambda:deepseek_case(config))
    def parallel():
        barrier=threading.Barrier(5)
        def run(name):barrier.wait();return model_case(name,config,source,root/('parallel-'+name))
        def qwen():barrier.wait();return qwen_case(config,source)
        with ThreadPoolExecutor(max_workers=5) as pool:
            futures={name:pool.submit(run,name) for name in MODELS};q=pool.submit(qwen)
            values={name:f.result() for name,f in futures.items()};values['qwen']=q.result()
        if max(values[n]['started_at'] for n in MODELS)>=min(values[n]['finished_at'] for n in MODELS):
            raise ValueError('The model requests did not overlap')
        return {'request_ids':[r for v in values.values() for r in v['request_ids']],'results':values}
    case('parallel',parallel)
    case('cancellation',lambda:cancellation_case(config,source,root/'cancellation'))
    def artifacts():
        if not all(name in results for name in MODELS):raise ValueError('Some model results are absent')
        if (source.stat().st_size,source.stat().st_mtime_ns)!=initial:raise ValueError('Validation changed the original source')
        return {'request_ids':[check_result(name,results[name],config) for name in MODELS],
                'input':str(source),'input_bytes':initial[0],'complete_candidates_and_traces':True}
    case('artifacts',artifacts)
    def ssh():
        from connections import remote_read
        import csv
        cfg=json.loads(Path(manifest['ssh']['config_path']).read_text());nodes=[]
        for node in cfg['nodes']:
            state=json.loads(remote_read(cfg,node,Path(node['remote_root'])/'node.json'))
            if state['deployment_id']!=manifest['deployment_id'] or state['node_index']!=node['node_index']:
                raise ValueError('Wrong SSH node identity')
            if any(p['exit_code'] is not None for p in state['services'].values()):raise ValueError('Cloud service process exited')
            if not state.get('hostname'):raise ValueError('Cloud node hostname evidence is missing')
            telemetry=remote_read(cfg,node,Path(cfg['persistent_root'])/'logs'/('node-'+str(node['node_index']))/'gpu-samples.jsonl')
            target=root/('gpu-node-'+str(node['node_index'])+'.jsonl');target.write_bytes(telemetry)
            peaks={}
            for line in telemetry.decode().splitlines():
                sample=json.loads(line)
                if sample['exit_code']!=0:raise ValueError('GPU telemetry failed on a cloud node')
                for row in csv.reader(sample['rows']):
                    index=int(row[1].strip());peaks[index]=max(peaks.get(index,0),int(row[3].strip()))
            if not peaks:raise ValueError('No GPU telemetry samples')
            nodes.append(dict(node_index=node['node_index'],verified=True,host_alias=node['host'],report_path=str(root/'ssh.json'),state=state,
                              gpu_samples_path=str(target),sampled_peak_memory_mib=peaks))
        expected={s['node_index'] for s in manifest['services'].values()}
        if {n['node_index'] for n in nodes}!=expected:raise ValueError('SSH node coverage is incomplete')
        manifest['ssh']['nodes']=nodes
        return {'request_ids':[],'nodes':nodes}
    case('ssh',ssh)
    passed=all(c['passed'] for c in checks.values())
    manifest['verification']={'passed':passed,'checks':checks,'unverified':[name for name,c in checks.items() if not c['passed']]}
    manifest['checked_at']=datetime.now(timezone.utc).isoformat()
    for name in manifest['services']:
        manifest['services'][name]['report_path']=checks[name]['report_path']
        manifest['services'][name]['ready']=checks[name]['passed']
    manifest['status']='services_verified' if passed else 'failed'
    validate_manifest(manifest,verify_evidence=passed)
    private_json(args.manifest,manifest)
    if not passed:raise SystemExit(1)


if __name__=='__main__':main()
