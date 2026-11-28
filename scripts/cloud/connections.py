"""Independent SSH tunnels and cloud credentials; never owned by an Agent session."""
from __future__ import annotations
import argparse
import copy
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))


def ssh_base(config,node):
    for key in ('host','user'):
        if not re.fullmatch(r'[A-Za-z0-9._-]+',node[key]):raise ValueError('Invalid SSH '+key)
    if not isinstance(node['port'],int) or not 0<node['port']<65536:raise ValueError('Invalid SSH port')
    socket=str(Path(config['socket_dir'])/('node-'+str(node['node_index'])))
    if len(socket.encode())>100:raise ValueError('SSH control socket path too long')
    command = ['ssh','-T','-p',str(node['port']),'-i',config['identity_file'],'-S',socket,
            '-o','BatchMode=yes','-o','IdentitiesOnly=yes','-o','StrictHostKeyChecking=accept-new',
            '-o','UserKnownHostsFile='+config['known_hosts_file'],'-o','ConnectTimeout=20',
            '-o','ServerAliveInterval=30','-o','ServerAliveCountMax=3']
    if node.get('proxy_endpoint'):
        proxy=['python3',config['azure_run'],'--mode','gpu','--','python',
               str(Path(__file__).with_name('azure_proxy.py')),'--config',config['config_path'],'--node-index',str(node['node_index'])]
        command+=['-o','ProxyCommand='+shlex.join(proxy),'-o','HostKeyAlias='+config['deployment_id']+'-node-'+str(node['node_index'])]
    return command+[node['user']+'@'+node['host']]


def forward_arguments(node):
    result=[]
    for item in node['forwards']:
        if any(not isinstance(item[k],int) or not 0<item[k]<65536 for k in ('local_port','remote_port')):
            raise ValueError('Invalid SSH forwarding port')
        result+=['-L',f'127.0.0.1:{item["local_port"]}:127.0.0.1:{item["remote_port"]}']
    return result


def control(config,node,action):
    command=ssh_base(config,node)
    return subprocess.run(command[:-1]+['-O',action,command[-1]],capture_output=True,text=True,timeout=30)


def remote_read(config,node,path):
    command=shlex.join(config.get('remote_prefix',[])+['cat','--',str(path)])
    result=subprocess.run(ssh_base(config,node)+[command],capture_output=True,timeout=30,check=True)
    return result.stdout


def read_process_identity(config,node,pid):
    """Fresh, read-only /proc evidence; never emit other process environment values."""
    if type(pid) is not int or pid<2:raise ValueError('Invalid external process PID')
    code="""import datetime,json,os,sys
from pathlib import Path
pid=int(sys.argv[1]);root=Path('/proc')/str(pid)
def identity():
    text=(root/'stat').read_text();fields=text[text.rfind(')')+2:].split()
    return dict(pid=int(text.split(' ',1)[0]),state=fields[0],pgid=int(fields[2]),
                session_id=int(fields[3]),start_ticks=int(fields[19]))
first=identity()
status={line.split(':',1)[0]:line.split(':',1)[1].split() for line in (root/'status').read_text().splitlines() if ':' in line}
gpu=None
for item in (root/'environ').read_bytes().split(b'\\0'):
    if item.startswith(b'CUDA_VISIBLE_DEVICES='):
        gpu=[int(part) for part in item.split(b'=',1)[1].decode().split(',')];break
if gpu is None:raise ValueError('External process has no explicit GPU assignment')
parts=(root/'cmdline').read_bytes().split(b'\\0')
if parts and parts[-1]==b'':parts.pop()
command=[os.fsdecode(part) for part in parts]
cwd=str((root/'cwd').resolve(strict=True))
last=identity()
if any(first[k]!=last[k] for k in ['pid','pgid','session_id','start_ticks']):
    raise ValueError('External process identity changed during inspection')
last.update(uids=list(map(int,status['Uid'])),gids=list(map(int,status['Gid'])),gpus=gpu,command=command,cwd=cwd,
            boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
            checked_at=datetime.datetime.now(datetime.timezone.utc).isoformat())
print(json.dumps(last))
"""
    command=shlex.join(config.get('remote_prefix',[])+['python3','-B','-c',code,str(pid)])
    result=subprocess.run(ssh_base(config,node)+[command],capture_output=True,check=True,timeout=30)
    return json.loads(result.stdout)


def external_model_state(config,node,remote,entry,name):
    label='Qwen' if name=='qwen' else 'SAM'
    manifest=json.loads(Path(config['manifest_path']).read_text())
    registry=json.loads(remote_read(config,node,entry['registry_path']))
    gpus=remote['services']['qwen']['gpus'] if name=='qwen' else manifest['services']['sam']['gpus']
    expected={'schema_version':1,'kind':'external_'+name+'_registry','management':'external',
              'manager':name+'-external-v1','service':name,'deployment_id':remote['deployment_id'],
              'job_id':manifest['job']['id'],'image_digest':manifest['image']['digest'],
              'code_snapshot_id':remote['code_snapshot_id'],'node_index':remote['node_index'],
              'node_instance_id':remote['node_instance_id'],'uid':remote['uid'],'gid':remote['gid'],
              'gpus':gpus,'registry_path':entry['registry_path']}
    if name=='sam':expected['record_path']=entry['record_path']
    if (manifest['deployment_id']!=remote['deployment_id']
            or manifest['code']['snapshot_id']!=remote['code_snapshot_id']
            or manifest['services'][name]['node_index']!=remote['node_index']
            or manifest['services'][name]['gpus']!=expected['gpus']):
        raise ValueError('External '+label+' manifest/node binding differs')
    if not expected['job_id'] or not expected['image_digest'] or not Path(entry['registry_path']).is_absolute():
        raise ValueError('External '+label+' requires a submitted job, image, and absolute registry path')
    for key,value in expected.items():
        if registry.get(key)!=value:raise ValueError('External '+label+' registry binding differs: '+key)
    if name=='qwen':
        if (registry['original_qwen']!=remote['services']['qwen']
                or type(registry['original_qwen']['exit_code']) is not int):
            raise ValueError('External '+label+' original supervisor process differs or is still active')
    elif registry['original_sam'] is not None or 'sam' in remote['services']:
        raise ValueError('External SAM requires a node without a supervisor SAM service')
    if name=='sam' and not Path(entry['record_path']).is_absolute():
        raise ValueError('External SAM record path must be absolute')
    instance_pattern=r'qwen-external-[0-9a-f]{32}' if name=='qwen' else r'[0-9a-f]{32}'
    if not re.fullmatch(instance_pattern,registry['instance_id']):
        raise ValueError('Invalid external '+label+' instance_id')
    for key in ['uid','gid','node_index','pid','pgid','sid','start_ticks']:
        if type(registry[key]) is not int or registry[key]<(2 if key in ['pid','pgid','sid'] else 1 if key=='start_ticks' else 0):
            raise ValueError('Invalid external '+label+' process identity: '+key)
    if not registry['boot_id'] or any(type(g) is not int or g<0 for g in registry['gpus']):
        raise ValueError('External '+label+' requires boot and GPU identities')
    revision=registry['runtime_revision']
    if (revision['id']!=registry['runtime_revision_id'] or revision['kind']!='external-'+name+'-launch'
            or not re.fullmatch('[0-9a-f]{64}',revision['helper_sha256'])):
        raise ValueError('Invalid external '+label+' runtime revision')
    registered=[item for item in manifest['code'].get('runtime_revisions',[]) if item.get('revision_id')==revision['id']]
    if (len(registered)!=1 or registered[0].get('kind')!=revision['kind']
            or registered[0].get('helper_sha256')!=revision['helper_sha256']
            or name not in registered[0].get('affected_services',[])):
        raise ValueError('External '+label+' runtime revision is not registered in the manifest')
    for action in ['status','stop']:
        command=entry[action+'_command']
        if (not isinstance(command,list) or not command or any(not isinstance(v,str) or not v or '\0' in v for v in command)
                or command!=registry['lifecycle'][action+'_argv']):
            raise ValueError('External '+label+' registered '+action+' command differs')
    process=read_process_identity(config,node,registry['pid'])
    current_expected={'pid':registry['pid'],'pgid':registry['pgid'],'session_id':registry['sid'],
                      'start_ticks':registry['start_ticks'],'boot_id':registry['boot_id'],
                      'uids':[registry['uid']]*4,'gids':[registry['gid']]*4,'gpus':registry['gpus'],
                      'command':registry['command'],'cwd':registry['cwd']}
    for key,value in current_expected.items():
        if process.get(key)!=value:raise ValueError('External '+label+' current process identity differs: '+key)
    if process.get('state') not in ['R','S','D','I'] or not process.get('checked_at'):
        raise ValueError('External '+label+' process is not running')
    for key in ['pid','pgid','session_id','start_ticks','uids','gids']:
        if registry['process'][key]!=process[key]:raise ValueError('External '+label+' launch process record differs: '+key)
    effective=dict(pid=registry['pid'],exit_code=None,gpus=registry['gpus'],management='external',
                   instance_id=registry['instance_id'],runtime_revision_id=revision['id'])
    evidence=dict(management='external',registry_path=entry['registry_path'],registry=registry,process=process,
                  status_command=entry['status_command'],stop_command=entry['stop_command'],status_source='fresh /proc')
    return effective,evidence


def read_node_state(config,node):
    known_root=node.get('remote_root')
    if known_root is not None and not Path(known_root).is_absolute():
        raise ValueError('Saved node runtime path is not absolute')
    state_path=Path(known_root)/'node.json' if known_root is not None else node['state_path']
    raw=remote_read(config,node,state_path)
    remote=json.loads(raw)
    if (remote['deployment_id']!=config['deployment_id'] or remote['node_index']!=node['node_index']
            or remote['code_snapshot_id']!=config['code_snapshot_id'] or not Path(remote['root']).is_absolute()
            or known_root is not None and Path(remote['root'])!=Path(known_root)):
        raise ValueError('SSH node identity or runtime path differs from deployment')
    if any(type(remote[k]) is not int or remote[k]<0 for k in ['uid','gid']):
        raise ValueError('Node service identity is missing')
    node['remote_root']=remote['root']
    external=node.get('external_services',{})
    if external:
        if set(external)-{'qwen','sam'}:raise ValueError('Only explicitly registered external Qwen and SAM are supported')
        original=copy.deepcopy(remote['services']);effective=copy.deepcopy(original);evidence={}
        for name,entry in external.items():
            try:effective[name],evidence[name]=external_model_state(config,node,remote,entry,name)
            except (KeyError,TypeError) as exc:raise ValueError('Incomplete external '+name+' registration or process evidence') from exc
        remote.update(canonical_node_json=raw.decode() if isinstance(raw,bytes) else raw,
                      supervisor_services=original,external_services=evidence,effective={'services':effective})
    return remote


def deliver_secret(config,node,remote_path,*,owner):
    # The credential travels only on SSH stdin, never argv, stdout, JSON or logs.
    code="""import os,sys
from pathlib import Path
p=Path(sys.argv[1]);uid,gid=map(int,sys.argv[2:4])
if (os.geteuid(),os.getegid())!=(uid,gid):
    os.setgroups([]);os.setgid(gid);os.setuid(uid)
if p.exists():
    with p.open('rb') as f:assert f.read(1), 'Existing service credential is empty'
else:
    p.parent.mkdir(parents=True,exist_ok=True,mode=0o700)
    data=sys.stdin.buffer.read();assert data.strip() and not any(c.isspace() for c in data.strip().decode())
    with os.fdopen(os.open(p,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600),'wb') as f:f.write(data)
    with p.open('rb') as f:assert f.read(1)
"""
    with Path(config['credential_source']).open('rb') as source:
        subprocess.run(ssh_base(config,node)+[shlex.join(config.get('remote_prefix',[])+['python3','-c',code,remote_path,*map(str,owner)])],
                       stdin=source,stdout=subprocess.DEVNULL,check=True,timeout=30)


def connect(config):
    from speech_agent.models.lifecycle import private_json
    from speech_agent.models.remote import http_call
    import httpx
    root=Path(config['client_root']);root.mkdir(parents=True,exist_ok=True,mode=0o700)
    Path(config['socket_dir']).mkdir(parents=True,exist_ok=True,mode=0o700)
    Path(config['known_hosts_file']).parent.mkdir(parents=True,exist_ok=True,mode=0o700)
    auth=root/'auth';auth.mkdir(exist_ok=True,mode=0o700)
    records={};services={};nodes=[];states={}
    for node in config['nodes']:
        base=ssh_base(config,node)
        if control(config,node,'check').returncode:
            subprocess.run(base[:-1]+['-M','-f','-N','-o','ExitOnForwardFailure=yes',*forward_arguments(node),base[-1]],check=True,timeout=30)
        remote=read_node_state(config,node);states[node['node_index']]=remote
        private_json(Path(config['config_path']),config)
        deliver_secret(config,node,remote['secret_file'],owner=(remote['uid'],remote['gid']))
        nodes.append({'node_index':node['node_index'],'verified':True,'host_alias':node['host'],
                      'node_instance_id':remote['node_instance_id'],'state':remote})
    for node in config['nodes']:
        remote=states[node['node_index']]
        for forward in node['forwards']:
            name=forward['service'];url=f'http://127.0.0.1:{forward["local_port"]}'
            if name in node.get('external_services',{}):
                remote=read_node_state(config,node)
                next(item for item in nodes if item['node_index']==node['node_index'])['state']=remote
            service=remote.get('effective',{'services':remote['services']})['services'][name]
            if name in {'sam','auk','stable_audio','ace_step'}:
                deadline=time.monotonic()+config['record_wait_seconds']
                record_path=(node['external_services'][name]['record_path'] if service.get('management')=='external'
                             else Path(node['remote_root'])/(name+'.json'))
                while True:
                    try:record=json.loads(remote_read(config,node,record_path));break
                    except subprocess.CalledProcessError:
                        if time.monotonic()>deadline:raise
                        time.sleep(2)
                if service.get('management')=='external' and (record['engine']!=name
                        or record['pid']!=service['pid'] or record['instance_id']!=service['instance_id']):
                    raise ValueError('External SAM service record differs from the registered process')
                token_path=auth/(name+'-'+record['instance_id'])
                if not token_path.exists():
                    with os.fdopen(os.open(token_path,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600),'wb') as stream:
                        stream.write(remote_read(config,node,record['token_file']))
                record.update(url=url,token_file=str(token_path))
                records[name]={k:record[k] for k in ['url','token_file','instance_id','contract']}
                status=http_call(url,token_path.read_text().strip(),'GET','/v1/health')
                if service.get('management')=='external' and status['instance_id']!=service['instance_id']:
                    raise ValueError('External SAM health instance differs from the registered process')
                identity=record['contract'];instance=record['instance_id'];ready=status['loaded']
            else:
                with httpx.Client(trust_env=False,timeout=10) as client:
                    response=client.get(url+('/health' if name=='deepseek' else '/v1/models'));response.raise_for_status();status=response.json()
                instance=(status['instance_id'] if name=='deepseek' else service['instance_id'] if service.get('management')=='external'
                          else remote['node_instance_id']+'-qwen-'+str(service['pid']))
                identity={'model':config['qwen_model'] if name=='qwen' else config['deepseek_model'],
                          'code_snapshot_id':remote['code_snapshot_id']}
                if service.get('management')=='external':
                    identity.update(management='external',runtime_revision_id=service['runtime_revision_id'])
                ready=True
            services[name]=dict(ready=ready,instance_id=instance,node_index=node['node_index'],
                gpus=service['gpus'],client_url=url,
                cloud_url=f'http://127.0.0.1:{forward["remote_port"]}',identity=identity,report_path=None)
            if service.get('management')=='external':services[name]['management']='external'
    connections=root/'connections.json'
    private_json(connections,dict(protocol_version='audio-artifacts/1',deployment_id=config['deployment_id'],services=records))
    client={'model_services':{'mode':'remote','enabled':list(records),'connection_file':str(connections)},
            'qwen':{'provider':'remote','remote':{'base_url':services['qwen']['client_url']+'/v1','model':config['qwen_model']}},
            'dsh':{'model':config['deepseek_model'],'base_url':services['deepseek']['client_url']+'/anthropic','api_key_file':config['credential_source']},
            'deepseek':{'model':config['deepseek_model'],'base_url':services['deepseek']['client_url'],'api_key_file':config['credential_source']}}
    for name,record in records.items():
        client[name]={k:v for k,v in record['contract']['inference'].items() if k!='pe_model'}
        client[name]['service_url']=record['url']
    private_json(root/'client-config.json',client)
    report={'deployment_id':config['deployment_id'],'services':services,'nodes':nodes,
            'scope':'SSH and health only; real inference verification still required'}
    private_json(root/'connection-report.json',report)
    manifest_path=Path(config['manifest_path'])
    manifest=json.loads(manifest_path.read_text())
    reused=(manifest['status']=='services_verified' and all(service['ready'] and
        service['instance_id']==manifest['services'][name]['instance_id'] and
        service['identity']==manifest['services'][name]['identity'] for name,service in services.items()))
    if reused:
        for name,service in services.items():service['report_path']=manifest['services'][name]['report_path']
    else:
        manifest['status']='submitted'
        manifest['verification']['passed']=False
        manifest['verification']['unverified']=list(manifest['verification']['checks'])
        for check in manifest['verification']['checks'].values():check.update(passed=False,kind='not_run',report_path=None,request_ids=[])
    manifest['services']=services
    manifest['ssh'].update(config_path=config['config_path'],nodes=nodes,
        commands={action:[sys.executable,str(Path(__file__).resolve()),action,'--config',config['config_path']]
                  for action in ['connect','status','disconnect']})
    from deployment.services.manifest import validate_manifest
    validate_manifest(manifest)
    private_json(manifest_path,manifest)
    print(json.dumps({'client_config_path':str(root/'client-config.json'),'connection_file':str(connections),'report_path':str(root/'connection-report.json')}))


def maintain(settings):
    """Restore exited SSH masters without rewriting deployment or service state."""
    for field in ['check_interval_seconds','connect_timeout_seconds']:
        value=settings[field]
        if type(value) not in [int,float] or not 0<value<float('inf'):
            raise ValueError(field+' must be a finite positive number')
    manifest=json.loads(Path(settings['manifest_path']).read_text())
    config=json.loads(Path(manifest['ssh']['config_path']).read_text())
    commands=[(node,ssh_base(config,node),forward_arguments(node)) for node in config['nodes']]
    print(json.dumps({'event':'maintenance_started','time':time.time(),'pid':os.getpid(),
                      'manifest_path':settings['manifest_path']}),flush=True)
    while True:
        for node,base,forwards in commands:
            event={'node_index':node['node_index']}
            try:
                current=control(config,node,'check')
                if current.returncode==0:continue
                print(json.dumps({**event,'event':'reconnecting','time':time.time(),
                                  'detail':current.stderr.strip()}),flush=True)
                result=subprocess.run(base[:-1]+['-M','-f','-N','-o','ExitOnForwardFailure=yes',
                                      *forwards,base[-1]],stdin=subprocess.DEVNULL,
                                      timeout=settings['connect_timeout_seconds'])
                event.update(event='reconnect_failed',returncode=result.returncode)
                if result.returncode==0:
                    current=control(config,node,'check')
                    event.update(event='reconnected' if current.returncode==0 else 'reconnect_failed',
                                 returncode=current.returncode,detail=current.stderr.strip())
            except subprocess.TimeoutExpired as exc:
                event.update(event='ssh_timeout',timeout_seconds=exc.timeout)
            print(json.dumps({**event,'time':time.time()}),flush=True)
        time.sleep(settings['check_interval_seconds'])


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['connect','status','disconnect','restart-service','stop-service','maintain'])
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--service')
    args=parser.parse_args();config=json.loads(args.config.read_text())
    if args.action=='maintain':return maintain(config)
    if args.action=='connect':return connect(config)
    if args.action in {'status','disconnect'}:
        results=[]
        for node in config['nodes']:
            result=control(config,node,'check' if args.action=='status' else 'exit')
            results.append({'node_index':node['node_index'],'connected':result.returncode==0,'detail':result.stderr.strip()})
        print(json.dumps(results));return
    import uuid
    selected=[node for node in config['nodes'] if any(f['service']==args.service for f in node['forwards'])]
    if len(selected)!=1:raise ValueError('Select exactly one configured service')
    node=selected[0]
    if args.service in node.get('external_services',{}):
        stop=node['external_services'][args.service].get('stop_command')
        raise ValueError(args.service+' is externally managed; supervisor stop/restart is disabled. Registered stop argv: '+json.dumps(stop))
    target=str(Path(node['remote_root'])/'controls'/(uuid.uuid4().hex+'.json'))
    payload=json.dumps({'service':args.service,'action':'restart' if args.action=='restart-service' else 'stop'})
    code='from pathlib import Path; import sys; p=Path(sys.argv[1]); f=p.open("x"); f.write(sys.stdin.read()); f.close()'
    subprocess.run(ssh_base(config,node)+[shlex.join(config.get('remote_prefix',[])+['python3','-c',code,target])],input=payload,text=True,check=True,timeout=30)
    print(json.dumps({'control_path':target,'requires_reconnect':True}))


if __name__=='__main__':main()
