"""Review the same audio with MOSS and Qwen, giving MOSS precedence on audible facts."""
from __future__ import annotations

import base64
import json
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import ProxyHandler, Request, build_opener


LISTENER_PROMPTS = Path(__file__).resolve().parents[2] / "resources/prompts/plugins/listener-experts"


def review_audio(expert, *, candidate_path, question, endpoint, timeout, generation, criteria=None, reference_path=None):
    """Send full file contents; server paths and project identifiers never cross nodes."""
    audio = {"candidate": candidate_path}
    if reference_path is not None:
        audio["reference"] = reference_path
    # The deployed /review endpoint passes question to the model as user text.
    question += "\n\n" + (LISTENER_PROMPTS / "moss.md").read_text().strip()
    body = {"expert": expert, "question": question, "criteria": criteria if criteria is not None else [],
            "generation": generation,
            "audio": {label: base64.b64encode(Path(path).read_bytes()).decode("ascii") for label, path in audio.items()}}
    request = Request(endpoint, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    try:
        with build_opener(ProxyHandler({})).open(request, timeout=timeout) as response:
            result = json.load(response)
    except HTTPError as error:
        raise RuntimeError(f"{expert} HTTP {error.code}: {error.read(4096).decode(errors='replace')}") from error
    if not isinstance(result, dict):
        raise ValueError(f"Invalid feedback from {expert}")
    text = result.get("evidence" if criteria else "description")
    partial = result.get("status") == "incomplete"
    if (result.get("expert") != expert or not isinstance(text, str) or (not text.strip() and not partial)
            or (criteria and result.get("judgment") not in ("accept", "revise", "uncertain")
                and not (partial and result.get("judgment") is None))):
        raise ValueError(f"Invalid feedback from {expert}")
    return result


def qwen_review(*, config, phase, timeline, audio_paths, moss_review, action, question, criteria, delegation,
                pre_adjustments=True):
    """Hear the labeled clips alongside the MOSS report in one structured request."""
    from speech_agent.perception.config import resolve_qwen
    from speech_agent.perception.transport import RemoteTransport

    settings = resolve_qwen(config)
    phase_prompt = "pre.md" if phase == "pre" else "assessment.md"
    instructions = (LISTENER_PROMPTS / "system.md").read_text() + (LISTENER_PROMPTS / phase_prompt).read_text()
    # Raw generations may include unfinished private reasoning. Send only the audible report.
    listening = {k: moss_review[k] for k in ("expert", "status", "judgment", "evidence", "description", "reason")
                 if k in moss_review}
    action_ctx = ({k: v for k, v in action.items() if k != "adjustments"}
                  if isinstance(action, dict) and not pre_adjustments else action)
    context = dict(phase=phase, delegation=delegation, question=question, criteria=criteria,
                   action=action_ctx, timeline=timeline, moss_listening=listening)
    if phase == "pre":
        excluded = {"goal"} if pre_adjustments else {"goal", "adjustments"}
        context = dict(phase=phase, timeline=timeline, moss_listening=listening,
                       delegated_goal=delegation["task"], hard_constraints=delegation["constraints"],
                       worker_intent=question, future_candidate_criteria=criteria,
                       proposed_action={k: v for k, v in action.items() if k not in excluded})
        if pre_adjustments:
            fields = {"decision": {"type": "string", "enum": ["allow", "adjust", "reject"]},
                      "changes": {"type": "object"}, "task_reasoning": {"type": "string"}}
        else:
            instructions += (
                "\n\nOverride: Parameter adjustment by the listener is disabled. Do NOT output 'adjust' or "
                "rewrite tool arguments. Return only decision ('allow' or 'reject') and task_reasoning. "
                "If parameters should change or the action has risks, choose 'reject' and provide clear "
                "auditory observations plus concrete natural-language suggestions for the DeepSeek worker."
            )
            fields = {"decision": {"type": "string", "enum": ["allow", "reject"]},
                      "task_reasoning": {"type": "string"}}
    else:
        verdicts = ["accept", "revise", "uncertain"] if criteria else ["not_requested"]
        if phase == "post" and not pre_adjustments:
            instructions += (
                "\n\nDo not write or modify tool JSON parameters. If acceptance is 'revise', provide clear "
                "auditory evidence and natural-language revision suggestions for the DeepSeek worker."
            )
        fields = {"task_reasoning": {"type": "string"}, "acceptance": {"type": "string", "enum": verdicts}}
    schema = {"type": "object", "additionalProperties": False, "properties": fields, "required": list(fields)}
    answer = RemoteTransport(settings).audio_json_once(instructions, context, audio_paths, schema)
    if (not isinstance(answer, dict)
            or not ((set(answer) == set(fields)) if pre_adjustments else (set(fields) <= set(answer)))
            or not isinstance(answer["task_reasoning"], str) or not answer["task_reasoning"].strip()):
        raise ValueError("Qwen listener must return the requested decision and task reasoning")
    if not pre_adjustments:
        answer = {k: answer[k] for k in fields}
    if phase == "pre":
        if pre_adjustments:
            if (answer["decision"] not in ("allow", "adjust", "reject") or not isinstance(answer["changes"], dict)
                    or (answer["decision"] == "adjust") != bool(answer["changes"])):
                raise ValueError("Invalid Qwen pre-action decision or changes")
        else:
            if answer["decision"] == "adjust":
                answer["decision"] = "reject"
            if answer["decision"] not in ("allow", "reject"):
                raise ValueError("Invalid Qwen pre-action decision")
            answer["changes"] = {}
        answer["reason"] = moss_review["description"]
    else:
        if answer["acceptance"] not in verdicts:
            raise ValueError("Invalid Qwen acceptance verdict")
        answer["evaluation"] = moss_review["evidence"] if criteria else moss_review["description"]
        assessment = "unassessed" if moss_review.get("status") == "incomplete" else moss_review.get("judgment")
        if criteria and answer["acceptance"] != assessment:
            answer["overruled_qwen_acceptance"] = answer["acceptance"]
            answer["acceptance"] = assessment
    return {"model": settings["model"], "auditory_source": "moss", **answer}


def qwen_review_solo(*, config, phase, timeline, audio_paths, action, question, criteria, delegation,
                     pre_adjustments=True):
    """Single-expert Qwen3-Omni listening review (Exp 3+: v2-SingleQwen, no MOSS-Audio)."""
    from speech_agent.perception.config import resolve_qwen
    from speech_agent.perception.transport import RemoteTransport

    settings = resolve_qwen(config)
    if phase == "pre":
        if pre_adjustments:
            instructions = (
                "You are the sole audio listening expert reviewing a proposed audio editing action before execution. "
                "Listen carefully to the supplied audio clip(s). Decide whether to 'allow' the proposed action, "
                "'adjust' adjustable arguments (only keys present in action.adjustments), or 'reject' it if the "
                "action cannot succeed on this audio. Return strict JSON with keys: "
                "decision ('allow'|'adjust'|'reject'), changes (object; empty unless decision=='adjust'), "
                "reason (brief factual auditory observation), task_reasoning (concise explanation grounded in the audio)."
            )
            context = dict(phase=phase, timeline=timeline,
                           delegated_goal=delegation["task"], hard_constraints=delegation["constraints"],
                           worker_intent=question, future_candidate_criteria=criteria,
                           proposed_action={k: v for k, v in action.items() if k != "goal"})
            fields = {"decision": {"type": "string", "enum": ["allow", "adjust", "reject"]},
                      "changes": {"type": "object"}, "reason": {"type": "string"},
                      "task_reasoning": {"type": "string"}}
        else:
            instructions = (
                "You are the sole audio listening expert reviewing a proposed audio tool action before execution. "
                "Listen carefully to the supplied audio clip(s). You do NOT modify or write tool parameters; "
                "you only decide 'allow' or 'reject'. "
                "Choose 'allow' when what you hear is consistent with the proposed action and its arguments can "
                "plausibly achieve the delegated goal without violating hard constraints. "
                "Choose 'reject' when the audio contradicts the proposed action, the target cannot be distinguished, "
                "the tool mismatches the task/audio, or parameters should be revised before running. "
                "Pay attention to clip roles and tool semantics: for generation/voice-cloning tools (such as "
                "AuK-generate-tool or ACEStep-generate-tool), a supplied reference_sample_id clip provides voice "
                "or style reference rather than source audio whose words must already match the target output. "
                "When rejecting, give factual auditory observations and concrete natural-language suggestions so "
                "the DeepSeek worker can revise the parameters itself and retry. "
                "Return strict JSON with keys: decision ('allow'|'reject'), "
                "reason (brief factual auditory observation; if rejecting, also state why and what to change), "
                "task_reasoning (concise audio-grounded explanation and, if rejecting, specific natural-language suggestions)."
            )
            context = dict(phase=phase, timeline=timeline,
                           delegated_goal=delegation["task"], hard_constraints=delegation["constraints"],
                           worker_intent=question, future_candidate_criteria=criteria,
                           proposed_action={k: v for k, v in action.items() if k not in ("goal", "adjustments")})
            fields = {"decision": {"type": "string", "enum": ["allow", "reject"]},
                      "reason": {"type": "string"},
                      "task_reasoning": {"type": "string"}}
    else:
        verdicts = ["accept", "revise", "uncertain"] if criteria else ["not_requested"]
        instructions = (
            "You are the sole audio listening expert inspecting audio clips for an audio editing workflow. "
            "Listen carefully to the supplied audio clip(s) (reference and/or candidate). "
            "Return strict JSON with keys: evaluation (factual auditory description and evidence for each criterion), "
            "task_reasoning (concise reasoning against the delegated goal and constraints), and "
            f"acceptance (one of {verdicts})."
        )
        if phase == "post" and not pre_adjustments:
            instructions += (
                " Do not write or modify tool JSON parameters; if acceptance is 'revise', provide clear factual "
                "auditory evidence and natural-language revision suggestions for the DeepSeek worker."
            )
        action_ctx = ({k: v for k, v in action.items() if k != "adjustments"}
                      if isinstance(action, dict) and not pre_adjustments else action)
        context = dict(phase=phase, delegation=delegation, question=question, criteria=criteria,
                       action=action_ctx, timeline=timeline)
        fields = {"evaluation": {"type": "string"}, "task_reasoning": {"type": "string"},
                  "acceptance": {"type": "string", "enum": verdicts}}
    schema = {"type": "object", "additionalProperties": False, "properties": fields, "required": list(fields)}
    answer = RemoteTransport(settings).audio_json_once(instructions, context, audio_paths, schema)
    if (not isinstance(answer, dict)
            or not ((set(answer) == set(fields)) if pre_adjustments else (set(fields) <= set(answer)))
            or not isinstance(answer["task_reasoning"], str) or not answer["task_reasoning"].strip()):
        raise ValueError("Solo Qwen listener must return the requested decision and task reasoning")
    if not pre_adjustments:
        answer = {k: answer[k] for k in fields}
    if phase == "pre":
        if pre_adjustments:
            if (answer["decision"] not in ("allow", "adjust", "reject") or not isinstance(answer["changes"], dict)
                    or (answer["decision"] == "adjust") != bool(answer["changes"])):
                raise ValueError("Invalid solo Qwen pre-action decision or changes")
        else:
            if answer["decision"] == "adjust":
                answer["decision"] = "reject"
            if answer["decision"] not in ("allow", "reject") or not isinstance(answer["reason"], str):
                raise ValueError("Invalid solo Qwen pre-action decision or reason")
            if not answer["reason"].strip():
                answer["reason"] = answer["task_reasoning"].strip()
            answer["changes"] = {}
    else:
        if not isinstance(answer["evaluation"], str) or answer["acceptance"] not in verdicts:
            raise ValueError("Invalid solo Qwen acceptance verdict")
    return {"model": settings["model"], "auditory_source": "qwen_only", **answer}


def listener_round(*, project, config, save, safe_error, phase, action, sample_id, reference_sample_id,
                   start_seconds, end_seconds, question, criteria, delegation):
    """Both listeners hear the requested intervals. Qwen also receives the MOSS report and task context."""
    from contextlib import ExitStack
    from speech_agent.perception.regions import AudioRegion

    if phase == "pre":
        if {"final_arguments", "tool_result"}.intersection(action):
            raise ValueError("Pre-review takes a proposed action without execution results")
        if reference_sample_id and reference_sample_id != action.get("original_arguments", {}).get("reference_sample_id"):
            raise ValueError("Pre-review reference must belong to the proposed action")
    selected = {"reference": reference_sample_id} if reference_sample_id else {}
    selected["source" if phase == "pre" else "candidate"] = sample_id
    regions = {role: AudioRegion.create(project.sample(sid).file_path, {"sample_id": sid}, start_seconds, end_seconds)
               for role, sid in selected.items()}
    timeline = [dict(role=role, sample_id=selected[role], source_start=region.start / region.sample_rate,
                     source_end=region.end / region.sample_rate, source_duration=region.frames / region.sample_rate)
                for role, region in regions.items()]
    expert_question = question
    if phase == "pre":
        expert_question = (
            "Listen independently before any tool has run. If two recordings are supplied, the first "
            "is the existing reference and the second is the original source. Read this quoted worker intent "
            "only to identify its audible target and constraints. It may also describe future work.\n"
            + json.dumps({"worker_intent": question, "proposed_arguments": action.get("original_arguments", {}),
                          "hard_constraints": delegation["constraints"]}, ensure_ascii=False)
            + "\nDescribe only your own observations of the source: whether and where the target is audible, "
              "similar events, protected sounds, and uncertainty. No processed audio or other listener's "
              "answer is available. Do not perform later reporting, publication, or candidate assessment."
        )
    if start_seconds is not None or end_seconds is not None:
        expert_question += "\n" + "\n".join(region.note(role) for role, region in regions.items())
    experts_cfg = config.get("loop", {}).get("experts", {})
    mode = experts_cfg.get("mode", "dual")
    pre_adjustments = experts_cfg.get("pre_adjustments", True)
    with ExitStack() as clips:
        paths = {role: clips.enter_context(region.materialize()) for role, region in regions.items()}
        if mode == "qwen_only":
            try:
                qwen_ans = qwen_review_solo(config=config.get("qwen", {}), phase=phase, timeline=timeline,
                                            audio_paths=paths, action=action, question=question,
                                            criteria=criteria, delegation=delegation,
                                            pre_adjustments=pre_adjustments)
            except (ValueError, RuntimeError) as error:
                return dict(phase=phase, timeline=timeline, reviews=[], qwen=None, qwen_error=safe_error(error),
                            review_status="incomplete", acceptance="unassessed")
            return dict(phase=phase, timeline=timeline, reviews=[], review_status="complete",
                        acceptance=qwen_ans.get("acceptance", "not_requested") if phase != "pre" else "not_requested",
                        qwen=qwen_ans)
        try:
            moss_review = review_audio("moss", **config["loop"]["experts"]["moss"], question=expert_question,
                                      criteria=[] if phase == "pre" else criteria, reference_path=paths.get("reference"),
                                      candidate_path=paths["source" if phase == "pre" else "candidate"])
        except (OSError, ValueError, RuntimeError) as error:
            return dict(phase=phase, timeline=timeline, reviews=[], qwen=None, moss_error=safe_error(error),
                        review_status="incomplete", acceptance="unassessed")
        save("listener_moss_evidence", dict(phase=phase, timeline=timeline, review=moss_review))
        partial = moss_review.get("status") == "incomplete"
        result = dict(phase=phase, timeline=timeline, reviews=[moss_review],
                      review_status="incomplete" if partial else "complete",
                      acceptance="unassessed" if partial else moss_review.get("judgment", "not_requested"))
        try:
            result["qwen"] = qwen_review(config=config.get("qwen", {}), phase=phase, timeline=timeline, audio_paths=paths,
                                         moss_review=moss_review, action=action, question=question, criteria=criteria,
                                         delegation=delegation, pre_adjustments=pre_adjustments)
        except (ValueError, RuntimeError) as error:
            result.update(qwen=None, qwen_error=safe_error(error), review_status="incomplete" if partial else "degraded")
        if phase == "pre" and result["review_status"] != "complete":
            result["acceptance"] = "unassessed"
            if result["qwen"] is not None:
                result["qwen_task_reasoning"] = result["qwen"]["task_reasoning"]
                result["qwen"] = None
    return result
