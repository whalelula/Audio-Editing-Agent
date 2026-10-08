# Local MOSS music evidence

MOSS returns musical observations and generation status, not a task-success verdict.
Instrument counts, tempo and A/B attribution can be inaccurate. Each input must be
nonempty and at most 30 seconds; reference B is checked separately. Inputs are sent
as the native ordered `audio_data=[A,B]`, with no concatenation or manual template.

The fixed sources and model are in `dependencies/sources.lock.json`:

- MOSS reference: OpenMOSS/MOSS-Music, `ad107c7ddaa06de168a0dfbc18d3e1e6a40c0e5e`.
- Runtime: OpenMOSS/sglang, `c28a945853c7fee357f55d976b8abce51874bd94`.
- Weights: OpenMOSS-Team/MOSS-Music-8B-Instruct,
  `fce7f8304e96cc2d3398b8106456cbb2ecec3139`.

The dedicated Python 3.12.15 environment uses the complete validated pip and Conda
locks under `dependencies/environments/moss_music*`. Setup installs dependencies
with no re-solving and checks the exact source checkout. The pinned source's
`python/` directory is first on `PYTHONPATH` for both preflight and serving; a fresh
installation does not require an old editable install or a PyPI SGLang package.

The official cuDNN 9.16.0.29 override conflicts with Torch 2.9.1's metadata requiring
9.10.2.21. Only that exact single `pip check` conflict is accepted and recorded;
any other consistency failure rejects installation. Existing environments are
read-only unless they were created and journaled by this installer.

Download weights explicitly using the server's network, the mirror, a resumable
Hugging Face download, and tmux. This is a large download; serving never downloads:

```bash
tmux new-session -s moss-download
HF_ENDPOINT=https://hf-mirror.com /path/to/dedicated/python -c '
from huggingface_hub import snapshot_download
snapshot_download("OpenMOSS-Team/MOSS-Music-8B-Instruct",
    revision="fce7f8304e96cc2d3398b8106456cbb2ecec3139",
    local_dir="/path/to/local/MOSS-Music-8B-Instruct", max_workers=4)
'
```

Set these fields in the local configuration (paths and GPU are explicit choices):

```json
{
  "model_services": {"enabled": ["moss_music"]},
  "moss_music": {
    "python": "/path/to/dedicated/bin/python",
    "checkpoint": "/path/to/local/MOSS-Music-8B-Instruct",
    "device": "cuda:0",
    "internal_port": 28007
  }
}
```

```bash
scripts/setup_env.sh --models moss_music --config /path/to/local.json
./run --config /path/to/local.json models start --engine moss_music
./run --config /path/to/local.json models validate --engine moss_music --audio /path/to/excerpt.wav
```

Setup records Python, source path/commit, official reference commit, local checkpoint,
fixed weight revision and the audited dependency exception. Missing download metadata
is disclosed as unknown provenance; conflicting metadata is rejected. Every required
local checkpoint shard is checked without hashing or modifying weights.

The wrapper uses port 18007 by default and starts its own loopback SGLang server on
28007. The internal port is configurable; an occupied port is rejected. One GPU is
selected explicitly by `device`; serving uses BF16, context/KV pool 4096,
one running request, prefill chunk 2048, memory fraction 0.8, no CUDA Graphs and
`conv_chunksize=1` while preserving the full official audio configuration.
Generation is greedy with at most 1024 new tokens. `finish_reason=length` or `abort`
returns partial evidence. The trace records ordered input coverage, parameters,
provenance, warnings and answer. It does not claim transcription accuracy.

SGLang inherits the JSONL worker's process group. Cancellation, timeout, server death
or malformed/oversize generation output unloads that owned group. The next service
request reloads it; completed results remain available. No unrelated service is
adopted, stopped, evicted or assigned a GPU automatically. The two-new-GPU limit
needs no TP2 sharing mode because controller measurements verified single-card
capacity with 4848 MiB minimum free on a 24 GiB RTX4090 across 15 completed inference cases.
This is a capacity finding for the fixed configuration, not an accuracy guarantee;
see [measured runtime and contradictory observations](music-perception-validation.md).

Python API:

```python
result = manager.music_analyze(source_path, question, output_dir,
                               reference_path=None)
```

Use neutral questions about observable instruments, vocals and rhythm. Do not inject
expected counts, known changes or a desired conclusion. Qwen independent A/B facts,
MuScriptor estimated MIDI and DSP measurements may disagree with MOSS; disclose
conflicts rather than selecting a preferred answer. Cache hits repeat existing
evidence and are not independent confirmations. MOSS prose timestamps remain local
to each excerpt; the project stores each input source offset to translate once.
Empty/partial results cannot establish absence in uncovered audio.
