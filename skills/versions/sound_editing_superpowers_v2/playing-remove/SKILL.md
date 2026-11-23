---
name: playing-remove
description: Use when calling playing_remove (main agent only) to remove an AudioClip from the Playlist.
---

# playing_remove

Remove an AudioClip from the Playlist (main agent only).

## Usage rules

- Inspect current clips (`playing-inspect`) first so only the intended Clip is removed.
- In multi-turn or multi-clip arrangements, preserve unrelated clips, source references, and accepted settings.
- Removing a Clip does not delete the underlying AudioSample from the asset library.
