"""Load the upstream SAM judge without unrelated metrics."""
from pathlib import Path

def load_sam_judge(repo):
    # Upstream eval.metrics.__init__ eagerly imports unrelated metrics using script-local
    # absolute imports. Load only the official judge module, without editing upstream.
    import importlib.util
    spec = importlib.util.spec_from_file_location('speech_agent_sam_judge', Path(repo) / 'eval/metrics/judge.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Judge
