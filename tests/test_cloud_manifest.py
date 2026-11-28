import copy
import json
from pathlib import Path
import pytest


def fixture_manifest():
    names=['sam','auk','stable_audio','ace_step','qwen','deepseek']
    return dict(schema_version=1,protocol_version='audio-artifacts/1',deployment_id='test-only',
        status='services_verified',checked_at='2026-11-10T00:00:00Z',client_config_path='/fixture/client.json',
        connection_file='/fixture/connections.json',image={'manifest_path':'/fixture/image.json','reference':'fixture:1','digest':'sha256:fixture'},
        code={'snapshot_id':'fixture','snapshot_path':'/fixture/code'},
        job={'id':'fixture','portal_url':'https://example.invalid','vc':'fixture','workspace':'fixture','region':'fixture','allocated_gpus':8,'sla_tier':'premium'},
        services={n:dict(ready=True,instance_id=n,node_index=int(n in {'stable_audio','ace_step'}),gpus=[],client_url='http://127.0.0.1:1',cloud_url='http://127.0.0.1:1',identity={'fixture':True},report_path='/fixture/report.json') for n in names},
        ssh={'config_path':'/fixture/ssh.json','nodes':[{'node_index':i,'verified':True} for i in range(2)],'commands':{'connect':[],'status':[],'disconnect':[]}},
        verification={'passed':True,'unverified':[],'checks':{n:dict(passed=True,kind='real',report_path='/fixture/report.json',request_ids=['fixture']) for n in names+['ssh','artifacts','parallel','cancellation']}})


@pytest.mark.parametrize('section,key',[('image','reference'),('image','digest'),('code','snapshot_id'),('code','snapshot_path'),('job','vc'),('job','workspace'),('job','region')])
def test_verified_requires_provenance(section,key):
    from deployment.services.manifest import validate_manifest
    manifest=fixture_manifest();manifest[section][key]=None
    with pytest.raises(ValueError): validate_manifest(manifest)


def test_all_service_nodes_require_ssh_evidence():
    from deployment.services.manifest import validate_manifest
    manifest=fixture_manifest();manifest['ssh']['nodes'].pop()
    with pytest.raises(ValueError,match='SSH'): validate_manifest(manifest)


def test_simulation_cannot_be_promoted_to_verified():
    from deployment.services.manifest import validate_manifest
    manifest=fixture_manifest();manifest['verification']['checks']['sam']['kind']='simulated'
    with pytest.raises(ValueError): validate_manifest(manifest)


def test_submitted_job_starts_with_a_portable_connection_manifest(tmp_path):
    from deployment.services.manifest import validate_manifest
    from scripts.cloud.submission import submitted_manifest

    cloud = json.loads((Path(__file__).resolve().parents[1]/'config/cloud.example.json').read_text())
    job = fixture_manifest()['job']
    image = dict(image_reference='fixture:tag', image_digest='sha256:fixture')
    result = submitted_manifest(tmp_path, tmp_path/'image.json', image, tmp_path/'code', cloud, job)
    validate_manifest(result)
    assert result['client_config_path'] == str(tmp_path/'client-config.json')
    assert result['services']['sam']['node_index'] == 1
    assert result['services']['deepseek']['node_index'] == cloud['deepseek']['node_index']
    assert set(result['verification']['unverified']) == set(result['verification']['checks'])
