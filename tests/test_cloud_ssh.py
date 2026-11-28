import pytest


def test_ssh_connections_use_private_loopback_and_independent_control(tmp_path):
    from scripts.cloud.connections import ssh_base,forward_arguments
    cfg={'identity_file':'/keys/private','known_hosts_file':str(tmp_path/'hosts'),'socket_dir':str(tmp_path/'sockets')}
    node={'node_index':1,'host':'fixture.example','port':2222,'user':'fixture',
          'forwards':[{'service':'ace_step','local_port':18005,'remote_port':18005}]}
    command=ssh_base(cfg,node)
    assert 'StrictHostKeyChecking=accept-new' in command
    assert command[-1]=='fixture@fixture.example'
    assert forward_arguments(node)==['-L','127.0.0.1:18005:127.0.0.1:18005']
    node['host']='fixture; unsafe'
    with pytest.raises(ValueError):ssh_base(cfg,node)


def test_azure_proxy_authentication_is_wrapped(tmp_path):
    from scripts.cloud.connections import ssh_base
    from scripts.cloud.azure_proxy import proxy_url
    cfg={'identity_file':'/keys/private','known_hosts_file':str(tmp_path/'hosts'),'socket_dir':str(tmp_path/'s'),
         'azure_run':'/actual/skill/azure_run.py','config_path':'/runtime/ssh.json','deployment_id':'fixture'}
    node={'node_index':1,'host':'proxy.example','port':22,'user':'azureuser','proxy_endpoint':'wss://proxy.example/job/node1'}
    command=ssh_base(cfg,node)
    proxy=next(x for x in command if x.startswith('ProxyCommand='))
    assert '/actual/skill/azure_run.py --mode gpu -- python' in proxy
    assert '--node-index 1' in proxy
    assert proxy_url(node['proxy_endpoint'])=='wss://proxy.example/job/node1/nbip/v1.0/ws-tcp'
    with pytest.raises(ValueError):proxy_url('http://proxy.example')


def test_azure_node_proxy_templates_are_expanded_per_node():
    from scripts.cloud.discover_connections import expand_proxy_endpoint
    template='wss://proxy.example/jobs/fixture/nodes/<nodeIndex>'
    assert expand_proxy_endpoint(template,0)=='wss://proxy.example/jobs/fixture/nodes/0'
    assert expand_proxy_endpoint(template,1)=='wss://proxy.example/jobs/fixture/nodes/1'
    with pytest.raises(ValueError):expand_proxy_endpoint('wss://proxy.example/<unknown>',1)


def test_connection_discovers_absolute_runtime_root_from_node_state(monkeypatch):
    import json
    from scripts.cloud import connections
    reads=[]
    state={'deployment_id':'fixture','code_snapshot_id':'snapshot','node_index':1,'uid':1000,'gid':1000,
           'root':'/job/work/outputs/runtime/fixture/node-1'}
    def remote(config,node,path):
        reads.append(str(path));return json.dumps(state).encode()
    monkeypatch.setattr(connections,'remote_read',remote)
    node={'node_index':1,'state_path':'/modelblob/run/logs/node-1/node.json'}
    result=connections.read_node_state({'deployment_id':'fixture','code_snapshot_id':'snapshot'},node)
    assert reads==['/modelblob/run/logs/node-1/node.json']
    assert node['remote_root']=='/job/work/outputs/runtime/fixture/node-1'
    assert result==state
    assert connections.read_node_state({'deployment_id':'fixture','code_snapshot_id':'snapshot'},node)==state
    assert reads==['/modelblob/run/logs/node-1/node.json','/job/work/outputs/runtime/fixture/node-1/node.json']
    assert node['state_path']=='/modelblob/run/logs/node-1/node.json'


def test_known_private_root_never_reads_blob_state(monkeypatch):
    import json
    from scripts.cloud import connections
    state={'deployment_id':'fixture','code_snapshot_id':'snapshot','node_index':0,'uid':9000,'gid':9000,'root':'/job/.private/node-0'}
    node={'node_index':0,'state_path':'/modelblob/logs/node-0/node.json','remote_root':state['root']}
    reads=[]
    def remote(config,node,path):
        reads.append(str(path))
        if str(path)==node['state_path']:raise FileNotFoundError('transient Blob state absence')
        return json.dumps(state).encode()
    monkeypatch.setattr(connections,'remote_read',remote)
    assert connections.read_node_state({'deployment_id':'fixture','code_snapshot_id':'snapshot'},node)==state
    assert reads==['/job/.private/node-0/node.json']


def test_private_state_failure_propagates_without_fallback_or_retry(monkeypatch):
    from scripts.cloud import connections
    node={'node_index':0,'state_path':'/modelblob/logs/node-0/node.json','remote_root':'/job/.private/node-0'}
    reads=[]
    def remote(config,node,path):
        reads.append(str(path));raise FileNotFoundError('private state unavailable')
    monkeypatch.setattr(connections,'remote_read',remote)
    with pytest.raises(FileNotFoundError,match='private state unavailable'):
        connections.read_node_state({'deployment_id':'fixture','code_snapshot_id':'snapshot'},node)
    assert reads==['/job/.private/node-0/node.json']


def test_private_state_cannot_change_previously_verified_root(monkeypatch):
    import json
    from scripts.cloud import connections
    node={'node_index':0,'state_path':'/modelblob/logs/node-0/node.json','remote_root':'/job/.private/node-0'}
    state={'deployment_id':'fixture','code_snapshot_id':'snapshot','node_index':0,'uid':9000,'gid':9000,'root':'/other/node-0'}
    monkeypatch.setattr(connections,'remote_read',lambda *a:json.dumps(state).encode())
    with pytest.raises(ValueError,match='runtime path'):
        connections.read_node_state({'deployment_id':'fixture','code_snapshot_id':'snapshot'},node)
    assert node['remote_root']=='/job/.private/node-0'


def test_discovery_records_state_path_without_guessing_cloud_workdir(tmp_path,monkeypatch):
    import json
    from types import SimpleNamespace
    from scripts.cloud import discover_connections as discovery
    manifest=tmp_path/'manifest.json';manifest.write_text(json.dumps({'job':{'id':'job','workspace':'ws'},'deployment_id':'fixture'}))
    cloud=tmp_path/'cloud.json';cloud.write_text(json.dumps({'deployment_id':'fixture','code_snapshot_id':'snapshot','nodes':[{'services':{'sam':[0]}}],
        'deepseek':{'node_index':0,'model':'ds'},'qwen':{'served_model_name':'q'},
        'runtime_root':'outputs/private-runtime','persistent_root':'/modelblob/run'}))
    options=tmp_path/'options.json';options.write_text(json.dumps({'remote_ports':{'sam':18002,'deepseek':18006},
        'local_ports':{'sam':28002,'deepseek':28006}}))
    monkeypatch.setenv('AZCOPY_AUTO_LOGIN_TYPE','AZCLI')
    monkeypatch.setattr(discovery.sys,'argv',['discover','--deployment-manifest',str(manifest),
        '--cloud-config',str(cloud),'--connection-options',str(options),'--subscription','s','--resource-group','r'])
    monkeypatch.setattr(discovery.subprocess,'run',lambda *a,**k:SimpleNamespace(stdout=json.dumps(
        {'ssh':{'type':'SSH','status':'Running','properties':{'ProxyEndpoint':'wss://proxy.example/nodes/<nodeIndex>'}}})))
    discovery.main()
    node=json.loads((tmp_path/'ssh-config.json').read_text())['nodes'][0]
    assert node['state_path']=='/modelblob/run/logs/node-0/node.json'
    assert 'remote_root' not in node


def test_secret_is_created_and_checked_as_service_user(tmp_path,monkeypatch):
    import os,shlex,stat,subprocess
    if os.name!='posix' or os.getuid()==0:pytest.skip('Ordinary POSIX user required')
    from scripts.cloud import connections
    source=tmp_path/'source';source.write_text('fixture-token')
    target=tmp_path/'service/secret';target.parent.mkdir()
    run=subprocess.run
    monkeypatch.setattr(connections,'ssh_base',lambda *a:[])
    monkeypatch.setattr(connections.subprocess,'run',lambda command,**kw:run(shlex.split(command[0]),**kw))
    cfg={'credential_source':str(source)};owner=(os.getuid(),os.getgid())
    connections.deliver_secret(cfg,{},str(target),owner=owner)
    assert target.read_text()=='fixture-token'
    assert target.stat().st_uid==owner[0] and stat.S_IMODE(target.stat().st_mode)==0o600
    target.chmod(0)
    try:
        with pytest.raises(subprocess.CalledProcessError):connections.deliver_secret(cfg,{},str(target),owner=owner)
    finally:target.chmod(0o600)



def test_maintenance_recovers_repeated_tunnel_loss_without_rewriting_deployment(tmp_path, monkeypatch, capsys):
    """An exited Azure proxy must not leave its SSH master permanently absent."""
    import json, os, sys
    from scripts.cloud import connections
    executable = tmp_path/'bin'/'ssh'; executable.parent.mkdir()
    executable.write_text('#!'+sys.executable+'\n'+r'''
import json,sys
from pathlib import Path
args=sys.argv[1:]
socket=Path(args[args.index('-S')+1])
if '-O' in args:
    raise SystemExit(0 if socket.exists() else 255)
with (socket.parent/'launches.jsonl').open('a') as stream:stream.write(json.dumps(args)+'\n')
fail=socket.parent/'fail-next'
if fail.exists():
    fail.unlink();print('fixture Azure proxy connection failed',file=sys.stderr);raise SystemExit(255)
socket.write_text('reconnected')
''')
    executable.chmod(0o755)
    monkeypatch.setenv('PATH',str(executable.parent)+os.pathsep+os.environ['PATH'])
    sockets=tmp_path/'sockets';sockets.mkdir()
    node0=sockets/'node-0';node0.write_text('original healthy node0')
    node1=sockets/'node-1'
    (sockets/'fail-next').touch()
    config=tmp_path/'ssh.json'
    config.write_text(json.dumps({'identity_file':'/fixture/key','known_hosts_file':str(tmp_path/'hosts'),
        'socket_dir':str(sockets),'deployment_id':'fixture',
        'nodes':[{'node_index':i,'host':'node'+str(i),'port':22,'user':'fixture',
                  'forwards':[{'service':'fixture','local_port':28001+i,'remote_port':18001+i}]} for i in [0,1]]}))
    manifest=tmp_path/'manifest.json'
    manifest.write_text(json.dumps({'deployment_id':'fixture','ssh':{'config_path':str(config)}}))
    unchanged={path:path.read_bytes() for path in [config,manifest]}
    ticks=[]
    def tick(seconds):
        ticks.append(seconds)
        if len(ticks)==1:
            assert not node1.exists()
        elif len(ticks)==2:
            assert node1.read_text()=='reconnected'
            node1.unlink()
        else:
            assert node1.read_text()=='reconnected'
            raise InterruptedError('fixture stop after recovery')
    from types import SimpleNamespace
    monkeypatch.setattr(connections,'time',SimpleNamespace(time=connections.time.time,sleep=tick))
    with pytest.raises(InterruptedError,match='fixture stop'):
        connections.maintain({'manifest_path':str(manifest),'check_interval_seconds':0.1,'connect_timeout_seconds':10})
    assert node0.read_text()=='original healthy node0'
    assert ticks==[0.1,0.1,0.1]
    attempts=[json.loads(line) for line in (sockets/'launches.jsonl').read_text().splitlines()]
    assert len(attempts)==3
    assert all(args[-1]=='fixture@node1' and '-M' in args and '-f' in args and '-N' in args and
               'ExitOnForwardFailure=yes' in args and '127.0.0.1:28002:127.0.0.1:18002' in args for args in attempts)
    events=[json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [event['event'] for event in events].count('reconnect_failed')==1
    assert [event['event'] for event in events].count('reconnected')==2
    assert all(path.read_bytes()==content for path,content in unchanged.items())


@pytest.mark.parametrize('field,value',[('check_interval_seconds',0),('check_interval_seconds',True),
    ('connect_timeout_seconds',-1),('connect_timeout_seconds',float('inf'))])
def test_maintenance_invalid_timing_fails_before_ssh(tmp_path,field,value):
    from scripts.cloud import connections
    settings={'manifest_path':str(tmp_path/'unused'),'check_interval_seconds':5,'connect_timeout_seconds':45}
    settings[field]=value
    with pytest.raises(ValueError,match=field):connections.maintain(settings)
