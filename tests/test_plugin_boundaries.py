"""Plugin ownership is explicit and old planning API names are not aliases."""
from audio_scenarios import rendered_mix
from pathlib import Path
import json
from speech_agent.configuration.loader import load_config
from speech_agent.dsh.profile import prepare_session_launch

import pytest

from speech_agent.execution.tools import TOOLS, CATALOG
from test_service import service, call

def test_audio_and_workflow_plugins_have_disjoint_tool_ownership():
    groups={name:{t['name'] for t in TOOLS if t['plugin']==name} for name in {t['plugin'] for t in TOOLS}}
    assert set(groups)=={'separation','editing','generation','python','moss-transcribe','workflow'}
    assert groups['moss-transcribe']=={'moss_transcribe'}
    assert groups['separation']=={'sam-separation-tool','ACEStep-separate-tool'}
    assert groups['editing']=={'AuK-edit-tool','StableAudio-edit-tool','ACEStep-edit-tool'}
    assert groups['generation']=={'AuK-generate-tool','StableAudio-generate-tool','ACEStep-generate-tool'}
    assert groups['python']=={'run_python'}
    assert groups['workflow']=={'workflow_finish','workflow_stop'}
    assert len(CATALOG)==len(TOOLS)


def test_old_planning_calls_are_rejected_and_python_updates_playback(service):
    before=service.project.snapshot()
    with pytest.raises(ValueError,match='Unknown tool'):
        call(service,'planning_update',clip_id=service.project.clips()[0].clip_id,properties={'gain':2})
    assert service.project.snapshot()==before
    clip_id = service.project.clips()[0].clip_id
    response = service.call('run_python', {'code': f'result = project.update_clip({clip_id!r}, gain=.5).gain'})
    assert response['result'] == .5
    assert service.project.snapshot()['playlist']['clips'][clip_id]['gain'] == .5


def test_launch_profiles_register_separation_and_python_before_agent_runs(tmp_path):
    config = load_config()
    prepared = prepare_session_launch(tmp_path/'session', 'http://localhost:1', 'token', config)
    profile = json.loads((Path(prepared['profile_path'])/'cordis.patch.yml').read_text())
    plugins = {row['id']: row for row in profile[1:]}
    assert {'speech-separation', 'speech-python'} <= plugins.keys()
    ready = plugins['session-control']['inject']
    assert {'speechSeparationReady', 'speechPythonReady'} <= set(ready)
    assert 'speechPlanningReady' not in ready


def test_separation_pair_can_replace_clip_and_export(service):
    import numpy as np
    import soundfile as sf
    source=service.project.original_sample_id
    result=call(service,'sam-separation-tool',sample_id=source,description='speech')
    service.project.replace_clip(service.project.clips()[0].clip_id, [result['target_id'],result['residual_id']])
    render=rendered_mix(service)
    audio,_=sf.read(render['path'])
    np.testing.assert_allclose(audio,.1,atol=1e-7)
    assert call(service,'workflow_finish',render_id=render['render_id'])['status']=='completed'
