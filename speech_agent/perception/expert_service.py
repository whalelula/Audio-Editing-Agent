"""One single-GPU listening expert per process, reachable through a loopback port."""
from __future__ import annotations

import argparse
import base64
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
from pathlib import Path
from queue import Queue
import re
import subprocess
import sys
import time
from uuid import uuid4

from speech_agent.perception.config import validate_moss_generation


def load_expert(root, *, worker):
    import torch
    from src.modeling_moss_audio import MossAudioModel
    from src.processing_moss_audio import MossAudioProcessor
    model = MossAudioModel.from_pretrained(
        str(root), dtype="auto", device_map="cuda:0", local_files_only=True).eval()
    processor = MossAudioProcessor.from_pretrained(str(root), local_files_only=True, enable_time_marker=True)
    rate = processor.config.mel_sr

    def prepare(wav, prompt):
        inputs = processor(text=prompt, audios=None if wav is None else [wav], return_tensors="pt").to(model.device)
        if wav is not None:
            inputs["audio_data"] = inputs["audio_data"].to(model.dtype)
            inputs["audio_input_mask"] = inputs["input_ids"] == processor.audio_token_id
        return inputs

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())

    def infer(wav, prompt, *, request_id, generation):
        with torch.cuda.stream(stream), torch.inference_mode():
            inputs = prepare(wav, prompt)
            stream.synchronize()
            started_ns = time.monotonic_ns()
            generated = model.generate(**inputs, do_sample=True, num_beams=1, **generation)
            ids = generated[0, inputs.input_ids.shape[1]:].tolist()
            ended_ns = time.monotonic_ns()
        print(json.dumps(dict(event="expert_generation", expert="moss", worker=worker, generation=generation,
                              request_id=request_id, started_ns=started_ns, ended_ns=ended_ns,
                              tokens=len(ids))), flush=True)
        answer = processor.decode(ids, skip_special_tokens=True).strip()
        if ids and ids[-1] == processor.tokenizer.eos_token_id:
            return answer, "stop"
        return answer, "length" if len(ids) == generation["max_new_tokens"] else "no_eos"

    return rate, infer


def prepare_review(body, expert, rate):
    import numpy as np
    import soundfile as sf

    if body.get("expert") != expert:
        raise ValueError("Requested expert does not match this service")
    question, criteria, audio = body["question"], body["criteria"], body["audio"]
    if not isinstance(question, str) or not question.strip():
        raise ValueError("A listening question is required")
    if not isinstance(criteria, list) or not all(isinstance(c, str) and c.strip() for c in criteria):
        raise ValueError("Expected a list of acceptance criteria")
    if set(audio) not in ({"candidate"}, {"candidate", "reference"}):
        raise ValueError("Expected candidate audio and optional reference audio")
    clips = {}
    for role, content in audio.items():
        # Decode the uploaded stream itself. Never interpret it as a URL or open a client path.
        data = base64.b64decode(content, validate=True)
        # libsndfile only sees the provided bytes. FFmpeg resamples raw PCM, with no media demuxer.
        try:
            pcm, original_rate = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
        except sf.LibsndfileError as exc:
            raise ValueError(f"Invalid {role} audio") from exc
        mono = pcm.mean(axis=1)
        if not mono.size:
            raise ValueError(f"Empty {role} audio")
        if original_rate != rate:
            converted = subprocess.run(
                ["ffmpeg", "-nostdin", "-v", "error", "-f", "f32le", "-ar", str(original_rate), "-ac", "1",
                 "-i", "pipe:0", "-ar", str(rate), "-f", "f32le", "pipe:1"],
                input=mono.astype("<f4", copy=False).tobytes(), capture_output=True, check=True)
            mono = np.frombuffer(converted.stdout, dtype="<f4").copy()
        clips[role] = mono
    return clips


LABELS = ("accept", "revise", "uncertain")
VERDICT_FIELD = re.compile(
    r"^(?:(?:my|the|final|corrected|candidate)\s+)*(?:verdict|judg[e]?ment|decision|answer)"
    r"(?:\s*[:=]\s*|\s+(?:is|should be)\s+)", re.I)
CORRECTION = re.compile(r"^(?:correction|corrected verdict|actually|on second thought)\s*[:,]\s*", re.I)
OTHER_HEADING = (r"(?:(?:the|format)\s+)?(?:reference|original|example|template)"
                 r"(?:\s+(?:answer|verdict|judg[e]?ment|recording|format))*\s*:")
NON_CANDIDATE = re.compile(r"(?:^|[\n.!?]\s*)" + OTHER_HEADING + r"\s*$", re.I)
NEXT_ANSWER = re.compile(r"^\s*(?:correction|corrected answer|final answer)\s*:", re.I | re.M)


def public_answer(reply):
    # Thinking can contain provisional JSON, including an apparent final verdict.
    return reply.rsplit("</think>", 1)[-1].partition("<think>")[0].strip()


def response_status(result, reply, finish_reason, reason=None):
    if finish_reason != "stop":
        stop_reason = "MOSS reached its token limit" if finish_reason == "length" else "MOSS ended without EOS"
        reason = f"{stop_reason}. {reason}" if reason else stop_reason
    if reason:
        result.update(status="incomplete", raw_text=reply, finish_reason=finish_reason, reason=reason)
    return result


def description(reply, finish_reason):
    text = public_answer(reply)
    reason = None if text else "No public observation"
    if "<think>" in reply.rsplit("</think>", 1)[-1]:
        reason = "Unfinished MOSS thinking"
    return response_status({"expert": "moss", "description": text}, reply, finish_reason, reason)


def interrupted_evidence(fragment, decoder):
    """Read only fully decoded top-level fields before the broken part."""
    cursor = 1
    while field := re.match(r'\s*"([^"\\]*)"\s*:\s*', fragment[cursor:]):
        try:
            value, end = decoder.raw_decode(fragment, cursor + field.end())
        except json.JSONDecodeError:
            break
        if field[1] == "evidence":
            return value
        comma = re.match(r"\s*,", fragment[end:])
        if not comma:
            break
        cursor = end + comma.end()
    return ""


def answer_parts(text):
    """Read whole top-level objects, leaving prose in its original order."""
    decoder = json.JSONDecoder()
    while opening := re.search(r"\{|\[(?=\s*[\[{])", text):
        prefix = re.sub(r"\x60{3}(?:json)?", "", text[:opening.start()], flags=re.I)
        other = NON_CANDIDATE.search(prefix)
        yield "prose", prefix[:other.start()] if other else prefix
        try:
            obj, end = decoder.raw_decode(text, opening.start())
        except json.JSONDecodeError:
            # Only resume at an explicit new answer. Nested fields are not new verdicts.
            if not other:
                fragment = text[opening.start():]
                evidence = interrupted_evidence(fragment, decoder) if fragment.startswith("{") else ""
                yield "malformed", {"evidence": evidence}
            correction = NEXT_ANSWER.search(text, opening.end())
            if not correction:
                return
            text = text[correction.start():]
            continue
        if not other:
            yield ("json", obj) if isinstance(obj, dict) else ("malformed", {})
        text = text[end:]
    yield "prose", text


def prose_verdict(part, verdict, evidence, confirm):
    prose = re.sub(r"\x60{3}(?:json)?|[\x60*]|__", "", part, flags=re.I)
    observations = []
    reading_other = False
    for sentence in re.split(r"(?<=[.!?;])\s+|\n+", prose):
        sentence = sentence.strip()
        if re.match(r"^(?:(?:final|corrected)\s+)?candidate(?:\s|:)", sentence, re.I):
            reading_other = False
            sentence = re.sub(r"^candidate\s*:\s*", "", sentence, flags=re.I)
        other = re.match(OTHER_HEADING, sentence, re.I)
        if other:
            reading_other = not sentence[other.end():].strip()
            continue
        if reading_other:
            continue
        correction = CORRECTION.match(sentence)
        if correction:
            sentence = sentence[correction.end():].strip()
            verdict, confirm = None, False
        field = VERDICT_FIELD.match(sentence)
        if field or correction:
            value = (sentence[field.end():] if field else sentence).strip()
            label, *reason = re.split(r",?\s+because\s+", value, maxsplit=1, flags=re.I)
            label = label.rstrip(".;!").strip(" '\"").lower()
            verdict = label if label in LABELS else None
            if verdict and reason:
                observations.append(reason[0])
            confirm = False
            if field or verdict:
                continue
        if re.search(r"\b(?:verdict|judg[e]?ment)\s*:", sentence, re.I):
            verdict, confirm = None, False
        elif sentence and not sentence.endswith(":"):
            observations.append(sentence)
    return verdict, "\n".join(observations) if observations else evidence, confirm


def moss_feedback(reply, infer, *, finish_reason="stop"):
    verdict, evidence = None, ""
    confirm = False
    for kind, part in answer_parts(public_answer(reply)):
        if kind == "prose":
            verdict, evidence, confirm = prose_verdict(part, verdict, evidence, confirm)
        elif part.get("role") not in ("reference", "original", "example"):
            observation = part.get("evidence", "")
            if isinstance(observation, list) and all(isinstance(s, str) for s in observation):
                observation = "\n".join(s.strip() for s in observation if s.strip())
            if isinstance(observation, str) and observation.strip():
                evidence = observation.strip()
            # Only known candidate keys (including the observed misspelling) carry verdicts.
            labels = [part[k] for k in ("judgment", "verdict", "judget") if k in part]
            verdict = labels[0] if labels and labels[0] in LABELS and all(v == labels[0] for v in labels) else None
            confirm = verdict is not None and len(labels) == 1 and "judget" in part

    reason = None
    if "<think>" in reply.rsplit("</think>", 1)[-1]:
        verdict = None
        reason = "Unfinished MOSS thinking"
    elif confirm and finish_reason == "stop":
        question = ("Copy the explicit value of the misspelled 'judget' key in the final candidate JSON. "
                    "Do not reassess the audio. Return only accept, revise, or uncertain.\n" + reply)
        confirmation, ending = infer(None, question)
        if ending != "stop" or public_answer(confirmation).strip("\x60* .\n") != verdict:
            verdict = None
            reason = "MOSS format confirmation disagreed with its written verdict"
    if not verdict:
        reason = reason or "No unambiguous explicit candidate verdict"
    elif not evidence:
        reason = "No explicit audible evidence"
    return response_status({"expert": "moss", "judgment": verdict, "evidence": evidence},
                           reply, finish_reason, reason)


def evaluate(body, expert, clips, infer):
    question, criteria = body["question"], body["criteria"]
    prompt = f"Listening question: {question}"
    if criteria:
        prompt += ("\nRequested conditions to check; they may or may not be satisfied:\n" +
                   "\n".join(f"- {c}" for c in criteria))
    original = None
    if "reference" in clips:
        ref_prompt = (prompt + "\nThis recording is the ORIGINAL. Describe the audible events relevant to the "
                      "question in one or two sentences. A candidate has not yet been supplied.")
        original = description(*infer(clips["reference"], ref_prompt))
        if original["description"]:
            prompt += "\nYour separate observations from the original recording: " + original["description"]
    if criteria:
        prompt += ('\nJudge the audio you are hearing now. End with one JSON object with keys "judgment" '
                   '(accept, revise, or uncertain) and "evidence" (specific audible observations). '
                   'Accept only if all criteria are met.')
    else:
        prompt += "\nGive a brief, complete description of what you actually hear in this recording."
    reply, finish_reason = infer(clips["candidate"], prompt)
    result = moss_feedback(reply, infer, finish_reason=finish_reason) if criteria else description(reply, finish_reason)
    if original and (original.get("status") or result.get("status")):
        if "status" not in result:
            response_status(result, reply, finish_reason, "Reference review incomplete")
        result["reference_review"] = original
    return result


def review_server(config, concurrency):
    expert = config["expert"]
    if expert != "moss":
        raise ValueError(f"Unknown expert: {expert}")
    if type(concurrency) is not int or concurrency not in (1, 2):
        raise ValueError("Expert concurrency must be 1 or 2")
    workers = Queue()
    for worker in range(concurrency):
        workers.put(load_expert(Path(config["model_path"]), worker=worker))

    class Handler(BaseHTTPRequestHandler):
        def respond(self, code, body, request_id=None):
            data = json.dumps(body, ensure_ascii=False).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            if request_id is not None:
                self.send_header("X-Request-ID", request_id)
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == "/health":
                self.respond(200, {"expert": expert, "ready": True, "concurrency": concurrency})
            else:
                self.send_error(404)

        def do_POST(self):
            if self.path != "/review":
                self.send_error(404)
                return
            request_id = uuid4().hex
            rate, infer = workers.get()
            try:
                try:
                    body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                    generation = body["generation"]
                    validate_moss_generation(generation)
                    clips = prepare_review(body, expert, rate)
                except (KeyError, TypeError, ValueError) as exc:
                    self.respond(400, {"error": str(exc)}, request_id)
                    return
                try:
                    result = evaluate(body, expert, clips, partial(infer, request_id=request_id, generation=generation))
                except (RuntimeError, ValueError, subprocess.SubprocessError) as exc:
                    print(f"{type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
                    self.respond(502, {"error": str(exc)}, request_id)
                    return
            finally:
                workers.put((rate, infer))
            self.respond(200, result, request_id)

    return ThreadingHTTPServer(("127.0.0.1", config["port"]), Handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    capacity_path = args.config.with_name("expert-concurrency.json")
    concurrency = json.loads(capacity_path.read_text())[config["expert"]] if capacity_path.exists() else 1
    with review_server(config, concurrency) as server:
        print(f"{config['expert']} ready on {server.server_address} ({concurrency} workers)", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
