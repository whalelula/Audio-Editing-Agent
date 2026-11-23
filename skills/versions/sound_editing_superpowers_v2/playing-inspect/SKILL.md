---
name: playing-inspect
description: Use when calling playing_inspect to read current Playlist clips, properties, and source metadata.
---

# playing_inspect

Read current Playlist clips, playback properties, and AudioSample metadata.

## Usage rules

- `playing_inspect` reads **metadata and playback state**, not audible content.
- Always inspect existing clips before adopting candidates, updating properties, or adding new clips (to avoid duplicate clips or stale assumptions).
- Workers may call `playing_inspect` to read arrangement context, but only the main agent modifies Playing.
