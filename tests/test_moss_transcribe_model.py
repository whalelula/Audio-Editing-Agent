import numpy as np
import pytest
import soundfile as sf

from speech_agent.models.errors import InvalidModelOutput
from speech_agent.models.moss_transcribe.runtime import parse_segments, prepare_audio


def test_parse_adjacent_turns_and_overlapping_speakers():
    raw = " [0.00][S01] Good morning, what time does the train leave?[2.57][2.34][S02] Yes. [laughs][3.10]\n"
    assert parse_segments(raw, 3.11) == [
        dict(speaker="S01", start_seconds=0., end_seconds=2.57, text="Good morning, what time does the train leave?"),
        dict(speaker="S02", start_seconds=2.34, end_seconds=3.10, text="Yes. [laughs]"),
    ]


@pytest.mark.parametrize("text", [
    "", "a plain answer", "[0][S01] partial", "[0][S01] ok[1]trailing prose",
    "[2][S01] reversed[1]", "[0][S01] exceeds source[7]", "[0][S01] [1]",
    "[0][S01] hi[S02] hello[2]", "[2][S01] later[3][0][S01] earlier[1]",
    "[0][S01] hi[1][1][S02] incomplete",
])
def test_unusable_answer_fails_with_original_text(text):
    with pytest.raises(InvalidModelOutput) as caught:
        parse_segments(text, 6.73)
    assert repr(text) in str(caught.value)


@pytest.mark.parametrize("source_rate", [16000, 44100, 48000])
def test_prepare_stereo_in_source_seconds(tmp_path, source_rate):
    # An impulse on one channel should be halved in the mono mix and stay at 0.25s.
    source = np.zeros((source_rate, 2), dtype=np.float32)
    source[source_rate // 4, 0] = 1
    path = tmp_path / "render.wav"
    sf.write(path, source, source_rate, subtype="FLOAT")
    waveform, params = prepare_audio(path, 16000)
    assert params == dict(source_sample_rate=source_rate, source_channels=2,
                          source_frames=source_rate, model_sample_rate=16000)
    assert waveform.shape == (16000,)
    assert np.argmax(waveform) == 4000
    assert waveform.sum() == pytest.approx(.5 * 16000 / source_rate, abs=.002)
