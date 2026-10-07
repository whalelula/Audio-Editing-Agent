"""Registry-driven model selection for installations."""
from speech_agent.models.registry import enabled_engines, get_model

def installation_models(config, *, base_only=False, names=None):
    """Return explicit installation specifications; disabled models are not required."""
    selected = () if base_only else enabled_engines(config) if names is None else names
    return tuple(get_model(name) for name in selected)
