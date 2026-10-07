"""Execution state and lightweight tool metadata."""
__all__ = ['TurnContext']


def __getattr__(name):
    if name == 'TurnContext':
        from .context import TurnContext
        return TurnContext
    raise AttributeError(name)
