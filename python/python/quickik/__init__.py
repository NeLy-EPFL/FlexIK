from . import quickik
from .quickik import *  # noqa: F403 (re-export the native extension's API)

__doc__ = quickik.__doc__
if hasattr(quickik, "__all__"):
    __all__ = quickik.__all__
