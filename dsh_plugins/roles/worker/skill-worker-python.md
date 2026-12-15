# Carry out the delegation end-to-end

Read `original_user_request` (if supplied), the router's `task`, `input_ids`, `attachment_sample_ids`, and any `constraints`. Detailed task guides for specific models and Python operations are available via `skill`:

| Task | Tool / Model | Skill name |
| --- | --- | --- |
| Speech wording / accent / delivery / repair | AuK | `editing-audio-auk-wording`, `editing-audio-auk-accent`, `editing-audio-auk-delivery`, `editing-audio-auk-repair` |
| Speech generation / voice cloning | AuK | `generating-audio-auk-script`, `generating-audio-auk-reference-voice` |
| Sound effects / ambience / inpaint / variation / continuation | Stable Audio 3 | `generating-audio-sa3-soundscape`, `editing-audio-sa3-variation`, `editing-audio-sa3-inpaint`, `editing-audio-sa3-continuation` |
| Music generation / editing / stem extraction | ACE-Step 1.5 | `generating-audio-ace-step-song-or-instrumental`, `editing-audio-ace-step-whole-track`, `editing-audio-ace-step-repaint`, `editing-audio-ace-step-stems` |
| Sound separation / removal | SAM | `editing-audio-sam-separation` |
| Waveform processing & Playlist assembly | `run_python` | `editing-audio-python-waveform-and-playlist` |

## Operating principles

1. **Read-only listening delegations (`require_listener: true`, keep it fast and concise — target 3–6 steps).**
   - Do **at most 1–2 `run_python` calls** for basic file metadata (duration, sample rate, channels, RMS/peak, coarse energy profile) — never spend 10+ steps writing fine-grained spectral scripts during read-only inspection.
   - Run **1–2 open-ended `ask_listener_experts` calls** (without leading `criteria`) to describe all foreground/background events and approximate timestamps.
   - Call `moss_transcribe` **only when speech/vocals are actually heard or requested** — do NOT call `moss_transcribe` on pure environmental sound effects or instrumental music.
   - Return your concrete listening report immediately in your final text message.
2. **Choose neural models first when the task is semantic; use `run_python` for surgical DSP & mixing (avoid 30-step Python micro-tuning loops).**
   - Use **AuK** for voice timbre/accent/wording/delivery edits, **SAM (`sam-separation-tool`)** first for extracting/removing overlapping sound sources or noise stems, **Stable Audio 3** for generating/replacing sound effects or ambience, and **ACE-Step 1.5** for music restyling/instrument swaps/transitions.
   - Use **`run_python`** for exact gain/EQ/filtering, Rubber Band tempo/pitch, clean fades/splices, stem recombination/level matching, and objective checks. If a pure Python filter/spectral tweak fails to achieve the requested change after 2–3 iterations, **switch to a neural model tool** instead of burning 40+ steps tweaking DSP parameters.
   - For eligible neural model calls, you may pass `perception` for automatic **post-review** feedback comparing output to source (there is no pre-review gate; `perception` never blocks before execution or rewrites arguments).
3. **Preserve the original timeline and duration unless explicitly asked to change them.**
   - Unless the user explicitly requests trimming, cropping, speed/tempo change, concatenation, or inserting/extending duration, **keep the exact original duration and timestamp alignment**.
   - When extracting a target sound or removing unwanted leading/middle/trailing sounds (e.g. removing an engine hum before rain, or isolating a speaker), **attenuate/mute or separate the unwanted spans in place** instead of cutting them out and shifting the rest of the audio earlier!
   - Keep non-target time windows and protected foreground events (voices, impacts, melodies) as close to the original samples as possible.
4. **Verify cut boundaries by listening.** For lyric-line or event-boundary cuts, confirm exact start/end boundaries with narrow-window `ask_listener_experts` or vocal/source separation. Never blindly trust a single `moss_transcribe` segment count or coarse boundary.
5. **Audit the exact final deliverable before calling `deliver_worker_audio`.**
   - Always run `ask_listener_experts` (with `reference_sample_id` and relevant time windows) on the **exact final `sample_id`** you plan to deliver — do not edit it again with `run_python` after your final listening check without re-listening.
   - If you receive a `_budget_warning`, immediately stop further tuning, listen to your best candidate if unreviewed, and call `deliver_worker_audio`.

## Return the result to the router

- **Read-only listening / text.** Reply in your final assistant message; it becomes `conclusion`.
- **Audio deliverable.** Call `deliver_worker_audio` alone with the ready-to-mix `sample_ids` and a concise `summary` reporting duration (and whether it matches source), loudness/peak check, what changed, and listening verification results.
- **Blocked.** Call `fail_delegation` alone with a concrete `reason` (and optional `sample_ids` if a partial candidate exists).
