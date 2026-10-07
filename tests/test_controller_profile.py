from pathlib import Path
from speech_agent.dsh.profile import build_profile, prepare_session_launch


def test_run_and_chat_mount_official_controller_and_compaction():
    rows = build_profile(Path('/runtime'), Path('/plugins'), 'deepseek-flash')[0]['insert']
    by_id = {row['id']: row for row in rows}
    assert {'token-meter', 'compaction', 'session-control'} <= by_id.keys()
    assert all('/src/' not in row['name'] and not row['name'].endswith('.ts') for row in rows)
    assert by_id['llm-deepseek']['name'] == '@deepseek-ai/dsh-llm-deepseek-api-key'
    assert not any('tool-fs' in row['name'] or 'tool-bash' in row['name'] for row in rows)


def test_shared_storage_and_private_profile_are_independent_of_audio_workspace(tmp_path):
    config = {'dsh': {'model': 'deepseek-flash', 'base_url': 'https://example.invalid/anthropic', 'api_key_env': 'DSH_KEY'},
              'deepseek': {'model': 'pe-model', 'base_url': 'https://pe.invalid'},
              '_dsh_session': {'home': str(tmp_path/'home'), 'store': str(tmp_path/'store'), 'cwd': str(tmp_path/'cwd')},
              '_installation': {'dsh': {'source_dir': '/runtime', 'node_path': '/node', 'cli_path': '/runtime/cli.js'}}}
    first = prepare_session_launch(tmp_path/'audio', 'http://localhost:1234', 'secret-token', config)
    second = prepare_session_launch(tmp_path/'audio', 'http://localhost:1234', 'secret-token', config)
    assert first['cwd'] == str(tmp_path/'cwd')
    assert first['env']['DSH_HOME'] == str(tmp_path/'home')
    assert first['command'] != second['command']
    assert first['command'][:2] == ['/node', '/runtime/cli.js']
    files = list((tmp_path/'home/profiles').rglob('cordis.patch.yml'))
    assert not (tmp_path/'audio').exists()
    assert len(files) == 2
    assert all(str(tmp_path/'store') in p.read_text() for p in files)
    assert all('secret-token' not in p.read_text() and 'pe-model' not in p.read_text() for p in files)
