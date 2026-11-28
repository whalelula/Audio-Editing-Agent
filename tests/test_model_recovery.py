"""Loopback-only acceptance of the batch's model recovery monitor."""
from contextlib import ExitStack
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

import httpx
import pytest

from scripts.cloud import model_recovery as recovery
from speech_agent.configuration.loader import load_settings
from speech_agent.models.artifacts import PROTOCOL, inference_settings, service_contract
from test_model_services import endpoint, host, wait


@pytest.fixture
def policy():
    values = json.loads(Path(recovery.__file__).with_suffix('.json').read_text())
    return dict(values, cooldown_seconds=0)


@pytest.fixture
def deployment(tmp_path):
    engine = 'stable_audio'
    token = tmp_path / 'test-token'
    token.write_text('test-token')
    profile = tmp_path / 'client.json'
    manifest = tmp_path / 'connections.json'
    cfg = {'model_services': {'mode': 'remote', 'enabled': [engine], 'connection_file': manifest.name}}
    profile.write_text(json.dumps(cfg))
    settings = load_settings(profile, required_engines=())
    hosts = []
    services = []
    with ExitStack() as stack:
        for slot in ('primary', 'replica'):
            path = tmp_path / slot
            path.mkdir()
            h = host(path, engine=engine)
            h.config[engine].update(inference_settings(settings, engine))
            h.config['deepseek'] = {'model': settings['deepseek']['model']}
            h.config['model_services'] = dict(deployment_id='fixture', code_snapshot_id='fixture',
                                              artifact_root=str(path / 'artifacts'))
            url = stack.enter_context(endpoint(h))
            hosts.append(h)
            services.append(dict(url=url, instance_id=h.instance_id, contract=service_contract(h),
                                 token_file=str(token)))
        primary, replica = services
        primary['replicas'] = [replica]
        cfg[engine] = dict(service_url=primary['url'])
        profile.write_text(json.dumps(cfg))
        manifest.write_text(json.dumps(dict(protocol_version=PROTOCOL, deployment_id='fixture',
                                            services={engine: primary})))
        yield hosts, profile, manifest


def test_idle_busy_and_lost_acknowledgement(tmp_path, deployment, policy):
    (h, _), _, manifest = deployment
    key = h.engine + '/' + h.instance_id
    service = json.loads(manifest.read_text())['services'][h.engine]
    journal = recovery.Journal(tmp_path)
    with httpx.Client(base_url=service['url'], headers={'Authorization': 'Bearer test-token'},
                      trust_env=False) as client:
        recovery.observe(key, h.status(), client, journal, policy)
        assert journal.records[key]['event'] == 'loaded'
        h.worker.close()
        for change in (dict(queued=1), dict(busy=True), dict(phase='loading'), dict(initialized=False)):
            recovery.observe(key, dict(h.status(), **change), client, journal, policy)
            assert journal.records[key]['event'] == 'waiting_for_host'
            assert not h.jobs

        class LostAck:
            def post(self, *args, **kwargs):
                client.post(*args, **kwargs).raise_for_status()
                raise httpx.ReadTimeout('simulated lost acknowledgement')

        (tmp_path / 'primary' / 'load-control.json').write_text('{"delay": 0.8}')
        with pytest.raises(httpx.ReadTimeout):
            recovery.observe(key, h.status(), LostAck(), journal, policy)
        journal = recovery.Journal(tmp_path)
        rid = journal.records[key]['request_id']
        recovery.observe(key, h.status(), client, journal, policy)
        assert journal.records[key]['event'] == 'preparing'
        recovery.observe(key, h.status(), client, journal, dict(policy, overdue_seconds=0))
        assert journal.records[key]['event'] == 'alert_prepare_overdue'
        assert wait(h, rid)['status'] == 'completed'
        recovery.observe(key, h.status(), client, journal, policy)
        assert journal.records[key]['event'] == 'prepare_completed'
        assert list(h.jobs) == [rid]
        assert h.status()['load_count'] == 2


def test_replica_recovers_when_primary_exhausts_three_attempts(tmp_path, deployment, policy):
    (h, replica), profile, _ = deployment
    key = h.engine + '/' + h.instance_id
    replica_key = replica.engine + '/' + replica.instance_id
    journal = recovery.Journal(tmp_path)
    h.worker.close()
    (tmp_path / 'primary' / 'load-control.json').write_text('{"fail": true}')
    for attempt in range(1, 4):
        recovery.poll(profile, 'fixture', journal, policy)
        rid = journal.records[key]['request_id']
        assert list(h.jobs)[-1] == rid
        assert wait(h, rid)['status'] == 'failed'
        recovery.poll(profile, 'fixture', journal, policy)
        assert journal.records[key]['attempts'] == attempt
    assert journal.records[key]['event'] == 'alert_retry_limit'
    replica.worker.close()
    recovery.poll(profile, 'fixture', journal, policy)
    assert wait(replica, journal.records[replica_key]['request_id'])['status'] == 'completed'
    for _ in range(2):
        recovery.poll(profile, 'fixture', journal, policy)
    assert len(h.jobs) == 3 and not h.status()['loaded']
    assert journal.records[key]['event'] == 'alert_retry_limit'
    assert len(replica.jobs) == 1 and journal.records[replica_key]['event'] == 'loaded'


def test_wrong_deployment_instance_and_unreachable_service(tmp_path, deployment, policy):
    (h, replica), profile, manifest = deployment
    h.worker.close()
    journal = recovery.Journal(tmp_path)
    recovery.poll(profile, 'different-deployment', journal, policy)
    assert journal.records['_connections']['event'] == 'alert_connections'
    assert not h.jobs
    original = json.loads(manifest.read_text())
    service = original['services'][h.engine]
    # Point the replica record at the primary. Even an authenticated live host must match its identity.
    replica_record = service['replicas'][0]
    replica_url = replica_record['url']
    replica_key = replica.engine + '/' + replica.instance_id
    replica_record['url'] = service['url']
    manifest.write_text(json.dumps(original))
    recovery.poll(profile, 'fixture', journal, policy)
    assert journal.records[replica_key]['event'] == 'alert_service'
    assert len(h.jobs) == 1 and not replica.jobs
    with socket.socket() as inaccessible:
        inaccessible.bind(('127.0.0.1', 0))
        replica_record['url'] = 'http://127.0.0.1:' + str(inaccessible.getsockname()[1])
        manifest.write_text(json.dumps(original))
        recovery.poll(profile, 'fixture', journal, policy)
    assert journal.records[replica_key]['event'] == 'alert_service'
    assert journal.records[replica_key]['problem'] == 'ConnectError'
    assert journal.records[replica_key].get('attempts', 0) == 0
    replica_record['url'] = replica_url
    manifest.write_text(json.dumps(original))
    recovery.poll(profile, 'fixture', journal, policy)
    assert journal.records[replica_key]['event'] == 'loaded'
    assert journal.records['_connections']['event'] == 'watching'


def test_manual_restart_rebinds_to_actual_batch_and_adopts_receipt(tmp_path, deployment):
    (h, _), profile, _ = deployment
    h.worker.close()
    state_dir = tmp_path / 'recovery'
    key = h.engine + '/' + h.instance_id
    program = """
import json, os, sys, time
from pathlib import Path
from scripts.cloud.model_recovery import supervise
from speech_agent.models.lifecycle import process_stamp
profile, directory, key, event = sys.argv[1:]
state_path = Path(directory, 'state.json')
with supervise(profile=profile, deployment_id='fixture', state_dir=directory):
    deadline = time.monotonic() + 9
    while time.monotonic() < deadline:
        state = json.loads(state_path.read_text())
        if state.get(key, {}).get('event') == event:
            break
        time.sleep(.02)
    else:
        raise AssertionError(state)
    assert state['_batch']['pid'] == os.getpid()
    assert state['_batch']['start_ticks'] and state['_batch']['start_ticks'] == process_stamp(os.getpid())
"""
    pids = []
    for event in ('prepare_accepted', 'prepare_completed'):
        subprocess.run([sys.executable, '-B', '-c', program, str(profile), str(state_dir), key, event],
                       cwd=Path(recovery.__file__).resolve().parents[2], check=True, timeout=30)
        state = json.loads((state_dir / 'state.json').read_text())
        assert state['_batch']['event'] == 'exited'
        assert state['_batch']['profile'] == str(profile)
        assert state['_batch']['deployment_id'] == 'fixture'
        pids.append(state['_batch']['pid'])
    assert len(set(pids)) == 2 and os.getpid() not in pids
    assert len(h.jobs) == 1 and h.status()['load_count'] == 2


def test_interrupted_submission_reuses_id_after_cooldown(tmp_path, deployment, policy):
    (h, _), _, manifest = deployment
    key = h.engine + '/' + h.instance_id
    service = json.loads(manifest.read_text())['services'][h.engine]
    journal = recovery.Journal(tmp_path)
    h.worker.close()

    class Disconnect:
        def post(self, *args, **kwargs):
            raise httpx.ConnectError('fixture never submitted the body')

    with pytest.raises(httpx.ConnectError):
        recovery.observe(key, h.status(), Disconnect(), journal, dict(policy, cooldown_seconds=45))
    rid = journal.records[key]['request_id']
    assert not h.jobs
    with httpx.Client(base_url=service['url'], headers={'Authorization': 'Bearer test-token'},
                      trust_env=False) as client:
        journal = recovery.Journal(tmp_path)
        recovery.observe(key, h.status(), client, journal, policy)
        assert not h.jobs and journal.records[key]['attempts'] == 1
        journal.record(key, 'submitting_prepare', retry_after=0)
        recovery.observe(key, h.status(), client, journal, policy)
        assert list(h.jobs) == [rid]
        assert wait(h, rid)['status'] == 'completed'
        recovery.observe(key, h.status(), client, journal, policy)
        assert journal.records[key]['event'] == 'prepare_completed'
