"""Plugin ownership is explicit and old planning API names are not aliases."""
from pathlib import Path
import importlib.util

import pytest

from speech_agent.execution.tools import TOOLS, CATALOG
from test_service import service, call

V1=Path(__file__).resolve().parents[1]


def test_audio_and_workflow_plugins_have_disjoint_tool_ownership():
    groups={name:{t['name'] for t in TOOLS if t['plugin']==name} for name in {t['plugin'] for t in TOOLS}}
    assert set(groups)=={'separation','editing','generation','dsp','playing','omni-lens','workflow'}
    assert groups['separation']=={'sam-separation-tool','ACEStep-separate-tool'}
    assert groups['editing']=={'AuK-edit-tool','StableAudio-edit-tool','ACEStep-edit-tool','YuE2-edit-tool'}
    assert groups['generation']=={'AuK-generate-tool','StableAudio-generate-tool','ACEStep-generate-tool','YuE2-generate-tool'}
    assert groups['playing']=={'playing_inspect','playing_add','playing_update','playing_remove','playing_replace','mixing_render'}
    assert groups['workflow']=={'workflow_finish','workflow_stop'}
    assert groups['dsp']=={'dsp_apply', 'dsp_midi_summary', 'dsp_midi_query', 'dsp_midi_compare', 'dsp_transients', 'dsp_envelope', 'YuE2-match-crop-tool'}
    assert len(CATALOG)==len(TOOLS)


def test_old_planning_calls_are_rejected_and_playing_updates_playback(service):
    before=service.project.snapshot()
    with pytest.raises(ValueError,match='Unknown tool'):
        call(service,'planning_update',clip_id=service.project.clips()[0].clip_id,properties={'gain':2})
    assert service.project.snapshot()==before
    result=call(service,'playing_update',clip_id=service.project.clips()[0].clip_id,properties={'gain':.5})
    assert result['gain']==.5
    assert call(service,'playing_inspect')['playlist']['clips'][result['clip_id']]['gain']==.5


def test_launch_profiles_register_separation_and_playing_before_agent_runs(tmp_path):
    spec=importlib.util.spec_from_file_location('plugin_boundary_launcher',V1/'speech_agent/dsh/profile.py')
    launcher=importlib.util.module_from_spec(spec);spec.loader.exec_module(launcher)
    rows=launcher.build_profile(Path('/source'), V1/'dsh_plugins','test')[0]['insert']
    plugins=[Path(r['name']).parent.name for r in rows if str(V1/'dsh_plugins') in r['name']]
    assert set(plugins)=={'separation','editing','generation','dsp','playing','omni-lens','task-context','workflow','subagent-context','session-control'}
    assert len(plugins)==10
    profile=tmp_path/'profile.yml'
    launcher._write_profile(profile,[{'insert':rows}],tmp_path)
    text=profile.read_text()
    assert 'speechSeparationReady' in text and 'speechPlayingReady' in text
    assert 'speechPlanningReady' not in text
    prepared=launcher.prepare_session_launch(tmp_path/'session','http://localhost:1','token',{
        'dsh':{},'deepseek':{'model':'test'},
        '_installation':{'dsh':{'source_dir':'/source','node_path':'/node'}},
    })
    session=(Path(prepared['profile_path'])/'cordis.patch.yml').read_text()
    assert 'speechSeparationReady' in session and 'speechPlayingReady' in session


def test_separation_pair_can_replace_playback_through_playing(service):
    import numpy as np
    import soundfile as sf
    source=service.project.original_sample_id
    result=call(service,'sam-separation-tool',sample_id=source,description='speech')
    call(service,'playing_replace',clip_id=service.project.clips()[0].clip_id,
         source_ids=[result['target_id'],result['residual_id']])
    render=call(service,'mixing_render')
    audio,_=sf.read(render['path'])
    np.testing.assert_allclose(audio,.1,atol=1e-7)
    call(service,'omni_review',criteria='Fulfill the requested change and preserve protected content',render_id=render['render_id'])
    assert call(service,'workflow_finish',render_id=render['render_id'])['status']=='completed'
