import importlib
import sys
import types

class LazyModule(types.ModuleType):
    """Stands in for a module, which is imported the first time one of its attributes is used.

    Unlike importlib.util.LazyLoader, it isn't put in sys.modules, so a module that replaces its own entry there as
    it imports (as colour-science does) imports normally. Every attribute is looked up on the module, so patching
    either one patches the module.
    """

    def module(self) -> types.ModuleType:
        """Returns the module, imported the first time."""
        state = types.ModuleType.__getattribute__(self, "__dict__")
        if("_module" not in state):
            state["_module"] = importlib.import_module(state["__name__"])
        return state["_module"]

    def __getattribute__(self, attr: str) -> object:
        return getattr(LazyModule.module(self), attr)

    def __setattr__(self, attr: str, value: object) -> None:
        setattr(LazyModule.module(self), attr, value)

    def __delattr__(self, attr: str) -> None:
        delattr(LazyModule.module(self), attr)

def lazy(name: str) -> types.ModuleType:
    """Returns the module, or a stand-in that imports it when first used if it isn't imported yet.

    Args:
        name: The module's name.

    Returns:
        The module, or its stand-in.
    """
    if(name in sys.modules):
        return sys.modules[name]
    return LazyModule(name)
