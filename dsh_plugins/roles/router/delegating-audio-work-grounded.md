# Exchange a task and its results with the audio worker

Call `delegate_audio_edit` once for a coherent audio goal. The call starts a fresh DeepSeek worker session with its own audio project. Include every required input. The worker chooses tools, checks their original results and corrects candidates within that session. For a model edit with audible acceptance, delegate the goal, allowed adjustments, protected material and acceptance conditions. Leave the call sequence to the worker unless the user specified it. A single eligible model call can locate the source target in its pre-check, execute the approved action and assess the candidate in its post-review. Require a separate measurement, listening call or retry only when the task or observed evidence calls for it. A new delegation cannot resume this session or access its private candidates.

## Send the brief

- `task` states the requested result, source and reference roles, the relevant source intervals, and which output to return. Identify the baseline when asking what changed. Preserve literal words, lyrics or comparison questions where given.
- `input_ids` contains actual AudioSample IDs available in the root library, including published assets from an earlier delegation when needed. Clip IDs, render IDs and paths cannot be passed here. Pure generation without a source or reference uses an empty list.
- `constraints` carries required preservation, scope, ordering and user-specified controls. Include any earlier evidence the worker needs, with its sample and interval. Ask for the audio IDs examined, the affected criteria and any uncertainty in its conclusion.
- **Verbatim-first before listening evidence.** Until a source has been heard, keep the user's target wording verbatim across `task`, `constraints` and `acceptance_criteria`. Do not inject unverified acoustic narrowing (e.g. adding "instrument", "typing", "accompaniment", "speech" or speaker/timbre attributes not stated by the user or confirmed by listening).
- **Separate hard goals from unverified assumptions.** For an unheard source, do not hardcode assumptions about what the audio contains or lock the worker to a guessed separation label or tool in `constraints`. Instead, state the user's goal and instruct the worker to begin with a neutral, open-ended listen to confirm the target's actual acoustic form and co-occurring background sounds before choosing an edit method.

| Intended result | Fields and evidence to request |
| --- | --- |
| Describe existing audio, its topic or overall impression, or give a descriptive comparison | Set `require_listener` to true. Put the question and compared sample roles in `task`. Leave `acceptance_criteria` empty. Ask the worker to call `ask_listener_experts` for the Listener Expert assessment on the named audio, with a reference for comparison. A description uses the listener's question without listener criteria. |
| Verify a specified engineering change, such as exact gain | Put the numerical or saved-state check in `task` and omit both `require_listener` and `acceptance_criteria`. For a gain multiplier, compare the saved waveform with the scaled input and verify the requested format. Publication and export add no listening requirement. If the user also asks how it sounds, include that distinct question for a standalone review. |
| Judge existing audio by listening, including an already published candidate | Set `require_listener` to true. Put explicit observable criteria in `task` for the worker to pass in the listener's `criteria` on the actual sample. Leave `acceptance_criteria` empty since the answer is text. |
| Create a new artifact with audible acceptance criteria | Supply a nonempty `acceptance_criteria` list covering the requested change and relevant preservation. Request an assessment of every delivered candidate against this exact list and the relevant original. A post-review of the selected candidate or a standalone review on its ID can supply the evidence. Check the actual corrected sample before publication. |
| Formal transcript, speaker timeline or known transcription prerequisite | Put every source requiring transcription in both `transcript_input_ids` and `input_ids`. Request MOSS-Transcribe-Diarize segments for each source and any evidence that supports a correction. Leave `transcript_input_ids` empty for a topic, impression or comparison alone. |
| Generation or editing without a requested description, evaluation or audible acceptance decision | Supply the brief, inputs and controls. The worker chooses suitable tools. For edits that depend on identifying an audible target, specify the target, protected material and hard bounds. The worker may combine the pre-check, execution and candidate review in one action. |

These requirements can apply together. For example, a transcript plus an assessment of intelligibility needs the relevant `transcript_input_ids`, `require_listener` set to true and explicit evaluation criteria in `task`. For each required listening judgment request MOSS-Audio's findings and Qwen's reasoning. Both experts hear the same intervals. Qwen grounds its decision in the original MOSS report and the task constraints. Attribute audible observations to MOSS. If a disagreement affects edit placement, ask the worker to check each candidate interval separately with the same neutral question. Keep the location unresolved if the evidence still conflicts.

## Example delegation

Tool arguments use JSON. Enclose field names and string values in double quotes, including each list item. Escape double quotes inside a string as `\"`. Use the current project's IDs and the user's actual requirements.

For a request to replace one spoken word, call `delegate_audio_edit` with:

```json
{
  "task": "Return the edited recording with the spoken word \"blue\" replaced by \"green\".",
  "input_ids": [
    "<source_id>"
  ],
  "constraints": [
    "Preserve the other words.",
    "Keep the original room tone."
  ],
  "acceptance_criteria": [
    "The speaker says \"green\" in place of \"blue\"."
  ]
}
```

## Read the reply

For example, a successful handoff includes these fields. Use the actual ID and conclusion returned by the tool.

```json
{
  "status": "success",
  "artifact_ids": ["<new_mix_id>"],
  "conclusion": "Delivered the full mix with the corrected word."
}
```

Read `status`, `artifact_ids`, `conclusion` and any `listener_reviews`. An information-only success may have empty `artifact_ids`. For formal transcription, read the returned `transcripts` with the conclusion. Match each record's `sample_id`, model and segments to the request, distinguishing the original segments from the worker's evidence-based corrections.

When the worker used SAM, `sam_pairs` lists the `source_id`, the sound `description`, its `target_id` and the remaining audio's `residual_id` for each separation. Pass either or both stem IDs in the next worker's `input_ids` to reuse that separation, including when the worker selected no final candidate. The worker's selection is recorded in `artifact_ids`. Listening evidence applies only to its named sample.

For each candidate in `artifact_ids`, check its role, coverage, `review_status` and `acceptance` before adopting it. For a required description, evaluation or acceptance decision, read the MOSS evidence, Qwen assessment or error, and the verdict for the intended audio. A tool success by itself says nothing about sound quality. Attribute audible facts to MOSS-Audio. If required evidence is missing, seek a focused recheck when the inputs and budget permit.

An `incomplete` handoff can publish a candidate for inspection. Reuse its `artifact_ids` as inputs to a focused listening call. A `degraded` review retains MOSS evidence and identifies the missing assessment. A `revise`, `uncertain` or `unassessed` verdict leaves acceptance unresolved. A listener formatting error alone gives no reason to regenerate the WAV or change the editing method. An empty `artifact_ids` list on failure means the worker selected no final candidate. If no supported action can supply essential evidence, use `workflow_stop` with that reason.
