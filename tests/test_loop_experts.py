"""Worker-safe transport, full-length pair preparation and output contracts."""
import base64
import io
import json
from urllib.request import Request

import numpy as np
import pytest
import soundfile as sf

from speech_agent.perception import expert_review
from speech_agent.perception.expert_service import description, evaluate, moss_feedback, prepare_review


def wav_bytes(values, rate):
    stream = io.BytesIO()
    sf.write(stream, values, rate, subtype="FLOAT", format="WAV")
    return stream.getvalue()


def test_moss_hears_complete_original_then_candidate():
    expert = "moss"
    ref = np.array([0.5, -0.25, 0.125], dtype=np.float32)
    candidate = np.array([0.25, 0.125], dtype=np.float32)
    audio = {key: base64.b64encode(wav_bytes(value, 16000)).decode()
             for key, value in [("reference", ref), ("candidate", candidate)]}
    clips = prepare_review({"expert": expert, "question": "Listen", "criteria": ["clear"],
                                         "audio": audio}, expert, 16000)
    heard = []

    def infer(wav, prompt):
        heard.append((wav, prompt))
        if len(heard) == 1:
            return "A door slam.", "stop"
        return '{"judgment":"revise","evidence":"The slam remains."}', "stop"

    response = evaluate({"question": "Listen", "criteria": ["clear"]}, expert, clips, infer)
    np.testing.assert_array_equal(heard[0][0], ref)
    np.testing.assert_array_equal(heard[1][0], candidate)
    assert response == {"expert": expert, "judgment": "revise", "evidence": "The slam remains."}
    assert "A door slam." in heard[-1][1] and "clear" in heard[-1][1]


def test_transport_sends_bytes_and_project_generation_settings(tmp_path, monkeypatch):
    source = tmp_path / "sample.wav"
    source.write_bytes(b"full audio bytes")

    generation = {"max_new_tokens": 123, "temperature": 0.75, "top_p": 0.85, "top_k": 12}

    class Opener:
        def open(self, request: Request, timeout):
            body = json.loads(request.data)
            assert body["expert"] == "moss" and body["generation"] == generation
            assert body["criteria"] == []
            assert body["question"].startswith("What is audible?\n\n")
            assert "[event] at [time in seconds or approximate range], identified by [audible cue]" in body["question"]
            assert base64.b64decode(body["audio"]["candidate"]) == source.read_bytes()
            assert str(source) not in request.data.decode()
            return io.BytesIO(json.dumps({"expert": body["expert"], "description": body["expert"] + " heard a voice"}).encode())

    monkeypatch.setattr(expert_review, "build_opener", lambda _: Opener())
    response = expert_review.review_audio("moss", endpoint="http://moss/review", timeout=10, generation=generation,
                                          candidate_path=source, question="What is audible?")
    assert response == {"expert": "moss", "description": "moss heard a voice"}


def test_empty_or_unfinished_observations_cannot_be_used_as_evidence():
    assert description("<think>private</think>Footsteps.", "stop")["description"] == "Footsteps."
    for reply in ("", "<think>unfinished", "<think>private</think>"):
        result = description(reply, "stop")
        assert result["status"] == "incomplete" and result["description"] == ""

def test_moss_only_confirms_an_explicit_verdict_and_preserves_its_evidence():
    reply = '{"judget":"revise","evidence":"There is a slam."}'
    questions = []

    def confirm(wav, prompt):
        assert wav is None and reply in prompt
        questions.append(prompt)
        return "revise", "stop"

    assert moss_feedback(reply, confirm) == {"expert": "moss", "judgment": "revise", "evidence": "There is a slam."}
    conflict = moss_feedback(reply, lambda *args: ("accept", "stop"))
    assert conflict["judgment"] is None and "disagreed" in conflict["reason"]
    missing_verdict = moss_feedback('{"evidence":"Slam remains."}', confirm)
    assert missing_verdict["judgment"] is None and missing_verdict["evidence"] == "Slam remains."
    missing_evidence = moss_feedback('{"judgment":"revise"}', confirm)
    assert missing_evidence["status"] == "incomplete" and missing_evidence["evidence"] == ""
    assert len(questions) == 1


@pytest.mark.parametrize(("reply", "verdict", "evidence"), [
    ("The opening knock is missing. Verdict: revise", "revise", "The opening knock is missing."),
    ('{"judgment":"accept","evidence":"A sound remains."}\nCorrection: '
     '{"judgment":"revise","evidence":"The opening knock is absent."}', "revise", "The opening knock is absent."),
    ('{"judgment":"accept","evidence":"A noise remains."}\n'
     'Correction: the opening knock is missing. Final verdict: revise.', "revise", "the opening knock is missing."),
    ('{"judgment":"accept","evidence":"A noise remains."}\nCorrection: revise', "revise", "A noise remains."),
    ('{"evidence":"She says \\"Verdict: accept\\".","judgment":"revise"}', "revise", 'She says "Verdict: accept".'),
])
def test_moss_reads_the_last_explicit_candidate_verdict(reply, verdict, evidence):
    feedback = moss_feedback(reply, None)
    assert feedback["judgment"] == verdict
    assert feedback["evidence"] == evidence


@pytest.mark.parametrize("answer", [
    "<think>Verdict: accept",
    'Reference verdict: accept',
    'The knock remains. Verdict: accept or revise.',
    'If the knock returns, verdict: accept.',
    '{"reference":{"judgment":"accept","evidence":"Knocking."}}',
    '{"judgment":"accept","evidence":"A knock."}\nCorrection: verdict: accept or revise.',
    '{"judgment":"accept","evidence":"A knock."}\nCorrection: {"judgment":"rev',
])
def test_moss_keeps_unresolved_answer_without_inventing_verdict(answer):
    result = moss_feedback(answer, None)
    assert result["status"] == "incomplete" and result["judgment"] is None
    assert result["raw_text"] == answer
    if answer.startswith("<think>"):
        assert result["evidence"] == ""


def test_truncated_moss_reports_text_and_never_promotes_it_to_complete():
    reply = "<think>private</think>The opening knock is missing. Verdict: revise"
    result = evaluate({"question": "Listen", "criteria": ["knock"]}, "moss", {"candidate": [1]},
                      lambda *args: (reply, "length"))
    assert result["raw_text"] == reply and result["finish_reason"] == "length"
    assert result["status"] == "incomplete" and result["judgment"] == "revise"
    assert result["evidence"] == "The opening knock is missing."


def test_truncated_reference_never_becomes_candidate_evidence():
    replies = iter([("<think>private original remark", "length"), ("Candidate footsteps.", "stop")])
    heard = []
    def infer(wav, prompt):
        heard.append(prompt)
        return next(replies)
    result = evaluate({"question": "Listen", "criteria": []}, "moss", {"reference": [0], "candidate": [1]}, infer)
    assert len(heard) == 2 and "private original remark" not in heard[-1]
    assert result["description"] == "Candidate footsteps." and result["status"] == "incomplete"
    assert result["reference_review"]["raw_text"] == "<think>private original remark"


@pytest.mark.parametrize("reply", [
    'Reference answer: {"judgment":"accept","evidence":"The reference is quiet."}',
    '{"judgment":"accept","verdict":"revise","evidence":"The ending remains."}',
    '[{"judgment":"accept","evidence":"One alternative."}]',
    'Format example: {"judgment":"accept","evidence":"Example."}',
    '{"judgment":"accept","evidence":"A knock."}<think>Wait, maybe not ...',
])
def test_moss_never_promotes_a_provisional_or_non_candidate_answer(reply):
    result = moss_feedback(reply, None)
    assert result["status"] == "incomplete" and result["judgment"] is None


def test_moss_corrected_answer_after_malformed_line():
    reply = ('{"judgment":"accept",,}\nCorrection:\n'
             '{"judgment":"revise","evidence":"The knock is absent."}')
    result = moss_feedback(reply, None)
    assert result["judgment"] == "revise" and result["evidence"] == "The knock is absent."


@pytest.mark.parametrize("suffix", [
    'Actually, my final verdict is revise.',
    '**Final judgment**: ' + chr(96) + 'revise' + chr(96) + '.',
])
def test_moss_prose_correction_preserves_observation(suffix):
    reply = '{"judgment":"accept","evidence":"The knock is absent."}\n' + suffix
    assert moss_feedback(reply, None) == {
        "expert": "moss", "judgment": "revise", "evidence": "The knock is absent."}


def test_moss_reference_comment_after_candidate_does_not_replace_its_verdict():
    reply = ('{"judgment":"revise","evidence":"Candidate knock is missing."}\n'
             'Original judgment: {"judgment":"accept","evidence":"Original knock."}')
    result = moss_feedback(reply, None)
    assert result["judgment"] == "revise" and result["evidence"] == "Candidate knock is missing."


def test_moss_preserves_complete_audible_field_from_interrupted_json():
    reply = '{"evidence":"The knock is missing.","judgment":"rev'
    result = moss_feedback(reply, None, finish_reason="length")
    assert result["evidence"] == "The knock is missing." and result["judgment"] is None
    assert result["raw_text"] == reply and result["status"] == "incomplete"


def test_complete_reference_is_preserved_when_candidate_is_truncated():
    replies = iter([("A knock in the reference.", "stop"), ("<think>still thinking", "length")])
    result = evaluate({"question": "Listen", "criteria": ["knock"]}, "moss",
                      {"reference": [0], "candidate": [1]}, lambda *_: next(replies))
    assert result["evidence"] == "" and result["judgment"] is None
    assert result["reference_review"]["description"] == "A knock in the reference."


def test_actual_infer_returns_decoded_tokens_when_generation_hits_limit(tmp_path, monkeypatch):
    import sys
    from unittest.mock import MagicMock
    from speech_agent.perception.expert_service import load_expert

    torch = MagicMock()
    processor_module, model_module = MagicMock(), MagicMock()
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "src.modeling_moss_audio", model_module)
    monkeypatch.setitem(sys.modules, "src.processing_moss_audio", processor_module)
    processor = processor_module.MossAudioProcessor.from_pretrained.return_value
    processor.return_value.to.return_value.input_ids.shape = (1, 4)
    processor.tokenizer.eos_token_id = 9
    processor.decode.return_value = "<think>unfinished"
    model = model_module.MossAudioModel.from_pretrained.return_value.eval.return_value
    model.generate.return_value.__getitem__.return_value.tolist.return_value = [6, 7]
    _, infer = load_expert(tmp_path, worker=0)
    result = infer(None, "Listen", request_id="truncated", generation={"max_new_tokens": 2})
    processor.decode.assert_called_once_with([6, 7], skip_special_tokens=True)
    assert result == ("<think>unfinished", "length")



@pytest.mark.parametrize("reply, verdict", [
    ('Reference:\nVerdict: accept', None),
    ('Original verdict: accept.\nCandidate: The knock is missing. Verdict: revise.', "revise"),
    ('The knock is missing. Verdict: "revise".', "revise"),
    ('The knock is missing. Verdict: revise because the attack was cut.', "revise"),
    ('{"judgment":"accept","evidence":"No knock."}\nI may need a different verdict: revise or uncertain.', None),
])
def test_moss_explicit_candidate_scope_and_unresolved_corrections(reply, verdict):
    result = moss_feedback(reply, None)
    assert result["judgment"] == verdict
    if verdict is None:
        assert result["status"] == "incomplete"

