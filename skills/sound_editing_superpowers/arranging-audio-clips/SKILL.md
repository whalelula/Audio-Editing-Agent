---
name: arranging-audio-clips
description: Use when adopting selected assets, changing playback gain, speed, pitch or bounds, or arranging AudioClips on the Playlist.
---

# Arrange playback

Only the main agent changes Playing. Read current clips and candidate metadata before adopting a source. New sessions start with an empty Playlist; the original input is a library asset and has no Clip. Use `playing_add` explicitly for each source selected for output. The first placed asset sets the output sample rate and channel count; no input duration is reserved as silence. Later turns retain accepted arrangements. Update intended instances and preserve unrelated clips, references and properties.

## Time and playback properties

`position` is Playlist time. `source_offset` and `source_end` are original-source time; null end means the source's end. The valid span is `0 <= source_offset < effective_end <= source.duration`; duration is `(effective_end - source_offset) / playback_rate`. Reset an end trim with `source_end=null`.

Within a Clip, Playlist time `t` maps to source time `source_offset + (t - position) * playback_rate`. Apply this mapping only to a known interval inside that Clip; it does not locate words. Clip pitch and speed are independent. Gain is linear: a relative dB adjustment multiplies the current gain by `10 ** (dB / 20)`. Positive and negative dB requests do not mean adding that number to gain.

## Adopt without duplicating changes

Use `playing_update` for an atomic source-and-properties change. DSP-baked effects must not be applied twice. If S2 came from S1 with bounds 2..6 and gain 2, replace the intended Clip with:

```json
{"clip_id":"C1","properties":{"source_id":"S2","source_offset":0,"source_end":null,"gain":1}}
```

Retain its position and any effects not already baked; reset playback_rate/pitch_semitones only if those effects were baked or the request requires a reset. `playing_replace` preserves properties and rejects invalid bounds on any replacement, so use it only when those properties fit every new source.

For separated/edited sources plus residual, replace the original Clip if it is already playing; adding parts over that Clip doubles content. On an empty Playlist, add only the selected parts needed for output. Review retained residuals as well as targets. If different parts need different properties, arrange them explicitly with the available Playing tools.

Inspect model output meaning before adding layers. Whole edited results replace an existing source Clip, or are added once when no such Clip exists; independent generated stems can be added. ACE local lego includes original audio outside its region and must not be blindly summed with the original. For prepended music, read source_offset_in_output and decide the resulting placement from the request; negative Clip positions are unsupported, so do not silently shift protected content.

In multi-input tasks, library/reference assets stay silent until explicitly placed. Transfer only the requested donor sources; inspect the final mixture against destination and donor requirements. In later turns, preserve accepted assets and unrelated Clip settings; compare the current arrangement and its sources without flattening it.

There is one Playlist: overlaps sum, gaps are silent, and positions cannot be negative. There are no tracks, automatic ripple, automatic splitting, envelopes or fades. Keep reliable source bounds; do not infer phrase cuts from ASR alone. Assets remain in their native format; playback converts them to the Playlist format.

Check actual properties, source references, duration and output peak. Where arrangement changes audible balance, overlap or timing, `reviewing-audio` must assess the rendered result. `finishing-sound-editing` owns final export and completion; rendering itself adds no normalization or limiter.
