from .hooks import DistEvalHook, EvalHook, OptimizerHook, HOOKS, DistSamplerSeedHook, Fp16OptimizerHook


def __getattr__(name):
    # Local integration: inference must not import the CARLA/PPO runner.
    from importlib import import_module

    modules = {
        'EpochBasedRunner': '.epoch_based_runner',
        'build_runner': '.builder',
        'IterBasedRunner': '.iter_based_runner',
        'IterLoader': '.iter_based_runner',
        'RLIterBasedRunner': '.iter_based_runner',
    }
    if name not in modules:
        raise AttributeError(name)
    value = getattr(import_module(modules[name], __name__), name)
    globals()[name] = value
    return value
