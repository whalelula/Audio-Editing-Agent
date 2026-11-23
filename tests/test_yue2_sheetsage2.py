"""Unit tests for YuE2 (generate/edit + PE), SheetSage2 (omni_music_transcribe_abc), and YuE2-match-crop-tool."""
from __future__ import annotations

import io
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from speech_agent.audio import Project
from speech_agent.configuration.loader import load_settings
from speech_agent.dsh.task_context import skill_options
from speech_agent.execution import TurnContext
from speech_agent.execution.catalogue import described_tools, required_engines
from speech_agent.execution.tools import ToolExecutor

ROOT = Path(__file__).resolve().parents[1]

SAMPLE_ABC = (
    'X:1\n'
    'T:\n'
    'M:4/4\n'
    'L:1/16\n'
    'Q:1/4=120\n'
    'V: Vocal clef=treble name="Vocal Melody" snm="Vocal"\n'
    'V: Ins clef=treble name="Ins Melody" snm="Inst."\n'
    'K:C\n'
    '% verse\n'
    'V: Vocal\n'
    '"C"C4E4G4E4|"G"D4G4B4G4|\n'
    'V: Ins\n'
    'Z2|\n'
)


def _tone(sr: int, seconds: float, freqs=(261.63, 329.63, 392.0)) -> np.ndarray:
    n = int(round(sr * seconds))
    t = np.arange(n, dtype=np.float32) / sr
    out = np.zeros(n, dtype=np.float32)
    seg = max(1, n // len(freqs))
    for i, f in enumerate(freqs):
        s, e = i * seg, min(n, (i + 1) * seg)
        out[s:e] = 0.25 * np.sin(2 * np.pi * f * t[s:e])
    return np.stack([out, out], axis=1)


def _fake_pe_response(payload: dict):
    class Resp(io.BytesIO):
        def __enter__(self):
            return self
        def __exit__(self, *args):
            self.close()

    body = json.dumps({
        'choices': [{'message': {'content': json.dumps(payload)}}],
        'usage': {'prompt_tokens': 10, 'completion_tokens': 20, 'total_tokens': 30},
    }).encode()
    return Resp(body)


def test_v2_config_and_skills_register_yue2_and_sheetsage2():
    cfg = load_settings(ROOT / 'config/versions/all_modality_v2_1123.json', required_engines=())
    assert set(required_engines(cfg)) == {'sam', 'auk', 'stable_audio', 'ace_step', 'yue2', 'sheetsage2'}
    tools = {t['name']: t for t in described_tools(cfg)}
    assert {'YuE2-generate-tool', 'YuE2-edit-tool', 'omni_music_transcribe_abc', 'YuE2-match-crop-tool'} <= tools.keys()
    assert tools['YuE2-generate-tool']['plugin'] == 'generation'
    assert tools['YuE2-edit-tool']['plugin'] == 'editing'
    assert tools['omni_music_transcribe_abc']['plugin'] == 'omni-lens'
    assert tools['YuE2-match-crop-tool']['plugin'] == 'dsp'

    core, dirs = skill_options(cfg)
    assert core == 'using-sound-editing-superpowers'
    v2_dir = Path(dirs[0])
    assert v2_dir.name == 'sound_editing_superpowers_v2'
    for skill_name in ('generation-yue2', 'editing-yue2', 'omni-music-transcribe-abc', 'dsp-yue2-match-crop'):
        assert (v2_dir / skill_name / 'SKILL.md').is_file()


def test_yue2_prompt_enhancer_preserves_lyrics_and_validates_boundaries(monkeypatch):
    from speech_agent.models.yue2.pe import YuEPromptEnhancer
    from speech_agent.models.score_timing import strip_abc_chords

    pe_path = ROOT / 'resources/prompts/yue2_pe.json'
    monkeypatch.setenv('DEEPSEEK_API_KEY', 'test-key')
    seen = []

    def fake_urlopen(req, timeout=120):
        body = json.loads(req.data.decode())
        seen.append(json.loads(body['messages'][1]['content']))
        return _fake_pe_response({
            'supported': True,
            'task_type': 'song_generate',
            'reason': '',
            'style': 'English, warm female vocal, acoustic piano pop, 120 BPM',
            'lyrics': '[Verse]\nShould not replace explicit lyrics',
            'lyrics_change_requested': False,
            'cot': 'full',
        })

    monkeypatch.setattr('speech_agent.models.yue2.pe.urlopen', fake_urlopen)
    pe = YuEPromptEnhancer(pe_path, {'model': 'deepseek-chat'})
    explicit_lyrics = '[Verse]\nCity lights begin to glow'
    out = pe.enhance({
        'instruction': 'Create a warm piano pop song',
        'operation': 'generate',
        'lyrics': explicit_lyrics,
    })
    assert out['lyrics'] == explicit_lyrics
    assert out['cot'] == 'full'
    assert out['style'].startswith('English, warm female vocal')

    # Edit mode provides abc_summary without mutating abc, and rejects off mode
    with pytest.raises(ValueError, match='editing requires cot full or melody'):
        pe.enhance({'instruction': 'Jazz cover', 'operation': 'edit', 'cot': 'off', 'abc': SAMPLE_ABC})

    def fake_edit_urlopen(req, timeout=120):
        body = json.loads(req.data.decode())
        seen.append(json.loads(body['messages'][1]['content']))
        return _fake_pe_response({
            'supported': True,
            'task_type': 'instrumental_cover',
            'reason': '',
            'style': 'instrumental, no vocals, warm jazz guitar, 120 BPM',
            'lyrics': '[Instrumental]',
            'lyrics_change_requested': False,
            'cot': 'melody',
        })

    monkeypatch.setattr('speech_agent.models.yue2.pe.urlopen', fake_edit_urlopen)
    edit_out = pe.enhance({
        'instruction': 'Turn into an instrumental jazz guitar cover',
        'operation': 'edit',
        'instrumental': True,
        'abc': SAMPLE_ABC,
    })
    assert edit_out['abc'] == SAMPLE_ABC
    assert edit_out['cot'] == 'melody'
    assert edit_out['lyrics'] == '[Instrumental]'
    assert seen[-1]['has_abc'] is True
    assert seen[-1]['abc_summary']['tempo_quarter_bpm'] == 120.0
    assert '"C"' not in strip_abc_chords(SAMPLE_ABC)


def test_yue2_generate_has_no_match_crop_while_yue2_edit_auto_transcribes_and_crops(tmp_path):
    sr = 24000
    source_path = tmp_path / 'orig.wav'
    sf.write(source_path, _tone(sr, 4.0), sr, subtype='FLOAT')
    project = Project.create(tmp_path / 'project', source_path)

    calls = []

    def fake_sheetsage2(path, directory, *, melody_only=False, preset='default', max_seconds=None):
        calls.append(('sheetsage2', melody_only, preset))
        return {
            'abc': SAMPLE_ABC,
            'metadata': {
                'engine': 'SheetSage2',
                'duration_seconds': 4.0,
                'timing': {
                    'source_duration_seconds': 4.0,
                    'coverage_seconds': 4.0,
                    'first_measure_padding': {'status': 'none', 'padded': False},
                    'last_measure_padding': {'status': 'none', 'padded': False},
                },
            },
        }

    def fake_yue2(instruction, directory, *, operation='generate', style=None, lyrics=None,
                  cot=None, abc=None, instrumental=None, source_description=None,
                  cfg_scale=None, semantic_temperature=None, auto_transcribed_abc=False, seed=831001):
        calls.append(('yue2', operation, cot, auto_transcribed_abc, abc is not None))
        out_dir = Path(directory)
        out_dir.mkdir(parents=True, exist_ok=True)
        out_wav = out_dir / 'yue2_out.wav'
        # Make edit output 5.0s (4.0s matching tone embedded at 0.5s..4.5s) to exercise CENS match-crop
        if operation == 'edit':
            tone = _tone(sr, 4.0)
            padded = np.concatenate([np.zeros((int(0.5 * sr), 2), dtype=np.float32),
                                     tone,
                                     np.zeros((int(0.5 * sr), 2), dtype=np.float32)], axis=0)
            sf.write(out_wav, padded, sr, subtype='FLOAT')
        else:
            sf.write(out_wav, _tone(sr, 3.0), sr, subtype='FLOAT')
        return {
            'audio_path': str(out_wav),
            'score_path': None,
            'metadata': {
                'engine': 'YuE2',
                'operation': operation,
                'style': style or 'English, pop',
                'lyrics': lyrics or '[Instrumental]',
                'cot': cot or 'full',
                'input_abc': abc,
                'pe': {'prepared_params': {'style': style or 'English, pop', 'lyrics': lyrics or '[Instrumental]', 'cot': cot or 'full'}},
            },
        }

    def fake_omni_transcribe(path):
        calls.append(('omni_transcribe', Path(path).name))
        return 'City lights begin to glow'

    engines = SimpleNamespace(sheetsage2_transcribe=fake_sheetsage2, yue2_generate=fake_yue2)
    perception = SimpleNamespace(transcribe=fake_omni_transcribe)
    cfg = {'model_services': {'enabled': ['yue2', 'sheetsage2']}}
    service = ToolExecutor(project, cfg, engines=engines, perception=perception,
                           context=TurnContext.create(project.root, 'Music generation and editing'))

    # 1. YuE2-generate-tool: no match-crop, no sheetsage2 or omni_transcribe call
    gen = service.call('YuE2-generate-tool', {'instruction': 'Compose a gentle piano melody', 'instrumental': True})
    assert gen['operation'] == 'generate'
    assert 'matching' not in gen
    assert not any(c[0] == 'omni_transcribe' for c in calls)
    with pytest.raises(ValueError, match='YuE2-edit-tool'):
        service.call('YuE2-match-crop-tool', {'sample_id': gen['sample_id']})

    # 2. Explicit omni_music_transcribe_abc
    obs = service.call('omni_music_transcribe_abc', {'sample_id': project.original_sample_id})
    assert obs['kind'] == 'lead_sheet_transcription'
    assert obs['completion_status'] == 'complete'

    # 3. YuE2-edit-tool without abc/transcription_id -> auto-transcribes (abc + lyrics) + auto CENS match-crops
    edited = service.call('YuE2-edit-tool', {
        'sample_id': project.original_sample_id,
        'instruction': 'Rearrange as jazz',
        'cot': 'melody',
    })
    assert edited['matching']['status'] == 'matched', edited['matching']
    assert edited['matching']['crop_applied'] is True
    assert abs(edited['duration'] - 4.0) < 1e-4
    assert edited['duration_preparation']['branch'] == 'cens_dtw_cropped_asset'
    assert edited['transcription_abc'] == SAMPLE_ABC
    assert edited['transcription_lyrics'] == 'City lights begin to glow'
    assert ('sheetsage2', True, 'default') in calls
    assert any(c[0] == 'omni_transcribe' for c in calls)
    assert ('yue2', 'edit', 'melody', True, True) in calls

    # 4. DurationPreparation enforces prepared bounds on placement
    with pytest.raises(ValueError, match='prepared bounds'):
        service.call('playing_add', {'sample_id': edited['sample_id'], 'properties': {'source_end': 2.0}})
    clip = service.call('playing_add', {'sample_id': edited['sample_id']})
    assert abs(clip['duration'] - 4.0) < 1e-4
