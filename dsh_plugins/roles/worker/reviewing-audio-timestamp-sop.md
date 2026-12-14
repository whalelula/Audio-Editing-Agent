# Listen, diagnose and correct

Use the Listener Expert post-review of the actual candidate, or call `ask_listener_experts` on it and identify the appropriate reference by sample ID. Check both the requested change and the protected material. For removal, ask about leakage in the residual and damage to nearby speech, ambience or music. For assembled clips, ask about edit boundaries in the rendered mix. Use `run_python` on the relevant source interval for level or duration checks.

## Read the listening evidence

Every description, audible acceptance decision and quality evaluation needs Listener Expert evidence. For a standalone review send a focused, neutral `question` with the relevant `sample_id`. For comparisons supply the original `reference_sample_id`. A request for description uses no `criteria`. An evaluation supplies the requested audible conditions as `criteria`, including for a text-only judgment on an existing sample. For artifact acceptance, copy the entire nonempty `acceptance_criteria` array verbatim into `criteria` for each candidate to be delivered. For integrated listening supply the same conditions in `perception.criteria`. When `require_listener` is explicit, obtain evidence on the relevant input for a text answer or each audio candidate to publish.

Read the MOSS-Audio entry in `reviews` for the same sample, reference, question and conditions. It contains a `description` for a description request, or a `judgment` and `evidence` for an evaluation. Read Qwen's reasoning when available. For each condition, record what MOSS-Audio heard and identify any missing evidence.

Qwen hears the same intervals, reads the original MOSS account and assesses the requested conditions. Attribute audible observations to MOSS and the task judgment to Qwen. When a disagreement affects where to edit, follow the separate candidate-interval checks in `describing-audio`. Read `qwen.evaluation` for verbatim MOSS evidence and `qwen.task_reasoning` for Qwen's analysis. If an item is unresolved, ask a focused question about its interval or measure the relevant property. For a text assessment, distinguish met, failed and unresolved conditions; an honest negative or uncertain finding can answer the question. Read `review_status` and `acceptance`. When Qwen fails, report `qwen_error` alongside the MOSS evidence and verdict. An `unassessed` candidate still needs a judgment. Keep the original candidate ID for handoff.

## Correct within this session

Use the evidence to change the cause. For example, refine the SAM description on the original after finding leakage, or change a misplaced clip boundary and render the corrected arrangement. Obtain a fresh Listener Expert assessment for any required description, evaluation or acceptance on its ID. Keep the original acceptance criteria for the final check. If a required edit still fails, its hard conditions remain unresolved, or there is insufficient budget to recheck it, call `fail_delegation` with the specific reason and the selected candidate's `sample_ids`.

## Evidence authority and directional boundary revision

Separate physical measurements from semantic listening judgments:

- **`run_python` is authoritative for physical and engineering properties** (exact duration, sample rate, channel count, RMS/peak level, clipping, silence floor).
- **Listener Expert is authoritative for semantic content and audible edit boundaries** (whether a requested word/event was removed cleanly, whether a protected word or neighbor was clipped or leaked, and whether the splice sounds natural).
- When post-review flags a semantic or boundary defect and calls for revision, **do not overrule Listener Expert using RMS or duration measurements**. Adjust the cut boundary in the direction indicated by the audible defect (tighten/shift inward if protected speech or sound was clipped; widen/shift outward if part of the target still leaks), re-render, and obtain a fresh Listener Expert check.
