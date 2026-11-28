from pathlib import Path
from speech_agent.configuration.loader import load_config, load_settings
from speech_agent.dsh.profile import build_profile, prepare_session_launch


def test_run_and_chat_mount_official_controller_and_compaction():
    profile = build_profile(Path('/runtime'), 'deepseek-flash', load_settings(required_engines=()))
    rows = profile[0]['insert']
    by_id = {row['id']: row for row in rows}
    assert {'token-meter', 'compaction'} <= by_id.keys()
    assert 'session-control' in {row['id'] for row in profile[1:]}
    assert all('/src/' not in row['name'] and not row['name'].endswith('.ts') for row in rows)
    assert by_id['llm-deepseek']['name'] == '@deepseek-ai/dsh-llm-deepseek-api-key'
    assert not any('tool-fs' in row['name'] or 'tool-bash' in row['name'] for row in rows)


def test_shared_storage_and_private_profile_are_independent_of_audio_workspace(tmp_path):
    config = load_config()
    config['deepseek']['model'] = 'pe-model'
    config['_dsh_session'] = {name: str(tmp_path/name) for name in ('home', 'store', 'cwd')}
    first = prepare_session_launch(tmp_path/'audio', 'http://localhost:1234', 'secret-token', config)
    second = prepare_session_launch(tmp_path/'audio', 'http://localhost:1234', 'secret-token', config)
    assert first['cwd'] == str(tmp_path/'cwd')
    assert first['env']['DSH_HOME'] == str(tmp_path/'home')
    assert first['command'] != second['command']
    dsh = config['_installation']['dsh']
    assert first['command'][:2] == [dsh['node_path'], dsh['cli_path']]
    files = list((tmp_path/'home/profiles').rglob('cordis.patch.yml'))
    assert not (tmp_path/'audio').exists()
    assert len(files) == 2
    assert all(str(tmp_path/'store') in p.read_text() for p in files)
    assert all('secret-token' not in p.read_text() and 'pe-model' not in p.read_text() for p in files)
