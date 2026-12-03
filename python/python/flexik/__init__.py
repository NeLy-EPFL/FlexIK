from . import flexik
from .flexik import *  # noqa: F403 (re-export the native extension's API)

__doc__ = flexik.__doc__
if hasattr(flexik, "__all__"):
    __all__ = flexik.__all__
