# Verify and finish the user's request

Compare the current result with the stated requirements. Keep numeric checks tied to measured samples or renders and audible judgments tied to the samples heard, reference, actual time coverage and MOSS-Audio's observations and Qwen's assessment. Name omitted ranges, material disagreements or failed hard criteria. A prior candidate's review cannot certify a changed candidate or arrangement.

When a final mix needs audible acceptance, plan for the worker to assemble, render, review and publish the mixed sample inside the delegation. Inspect the root playback after adoption. If the root arrangement changes the sound again, obtain evidence on that version before claiming it meets audible criteria. A root `render_id` alone cannot serve as a delegated `input_ids` entry. Measurements on the current root render can establish technical properties.

| Result | Root action |
| --- | --- |
| Playback ready | Use `run_python` with `result = render_mix()` after the last Playlist change. Check duration, peak, `over_full_scale` and requested delivery properties. Call `workflow_finish` with the current `render_id` and a concise summary of the checks. |
| Explicitly standalone audio, unchanged playback | Identify the validated published sample IDs and any limitations. Finish without a render ID. |
| Analysis, transcript or justified no-op, unchanged playback | Deliver the requested text, preserving speaker and timing for a transcript. State the relevant evidence or reason and finish without a render ID. |
| Essential requirement failed or its evidence cannot be obtained | If the defect has a supported correction, keep the original criteria and recheck the affected result. Otherwise call `workflow_stop` with the concrete reason. |

Report what changed, what was verified and which artifact or text answers the request. A soft preference may remain partly satisfied; describe the actual result.
