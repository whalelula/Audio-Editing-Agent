---
name: working-with-sound-effects
description: Use when environmental sounds, ambience, sound events, effects or material timbre are targets or protected content, including mixtures with speech or music.
---

# Work with sound events and ambience

Identify what should be added, removed or changed and what must remain: source type, material, foreground/background role, number/order of events, rhythm, duration and other audible sources. Load analyzing-audio or reviewing-audio for the shared evidence method.

Use focused listening rather than a transcript to establish nonverbal sound facts. “The loudest complete event” requires identifying events and comparing their extent and level; a global peak alone does not identify the event. “Second knock” requires a reliable occurrence and time interval, not a guessed timestamp.

## Prepare a suitable result

- For standalone sound/ambience generation, specify audible source, texture, requested duration and prohibited content. Avoid accidental speech or music when the user excludes them.
- For whole-source timbre/material transformations, use a supported Stable Audio editing mode and a justified strength; preserve the requested event pattern and temporal structure through verification, not assumption.
- For local inpainting or continuation, use source-time bounds established by evidence. Stable continuation's target duration is the final total length, not the number of added seconds; the returned asset includes the original portion.
- To add a background while retaining an existing recording, independently generate the new layer and arrange it. Do not regenerate the original merely to add rain or waves when a separate layer can satisfy the task.
- For removal/extraction, select the correct SAM target or residual. A generic description such as “background” may capture protected content; describe the actual audible source. Verify retained outputs, not only the extracted target's score.

Use selecting-audio-models for supported operation choices; do not treat musical fx stems as general environmental-sound generation. Keep model outputs distinct from playback changes via preparing-audio-assets and arranging-audio-clips.

## Verify events and protection

Check source/material identity, intended change, event count/order, duration, unwanted sources and artifacts. When a request preserves rhythm or other content, compare against the original rather than merely asking whether the new sound exists. For additions, inspect final audibility and balance; for removals, inspect both residual leakage and damage to retained sounds.

A localized observation does not establish absence across the whole recording. Do not declare all beeps removed after checking only one occurrence. When a required location or distinction stays uncertain, use the shared correction/stop rules instead of inventing precise timing.
