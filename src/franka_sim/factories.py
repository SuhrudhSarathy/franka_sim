"""Resolve a policy spec (as given to ``--policy``) into a factory ``factory(env) -> policy``.

Specs:

* ``"scripted"``: the task's scripted expert (``franka_sim.policies.make_policy``).
* an alias in ``FACTORY_ALIASES``, e.g. ``"savannah"`` (``franka_sim.policies.savannah``).
* ``"module.path:factory"``: any importable callable ``factory(env, **kwargs)``.
* ``"remote:ws://host:port"``: a policy served by ``scripts/serve_policy.py`` (needs the ``server``
  extra; imported only for this case, so local policies don't need it).

``kwargs`` are bound to the factory (``--policy-kwargs``).
"""

from __future__ import annotations

import importlib
from collections.abc import Callable
from functools import partial

# Short names for policy factories that ship with franka_sim.
FACTORY_ALIASES = {"savannah": "franka_sim.policies.savannah:make"}


def load_factory(spec: str, kwargs: dict | None = None) -> Callable:
    """``"scripted"``, an alias, ``"module.path:factory"`` or ``"remote:ws://host:port"`` ->
    ``factory(env)``."""
    kwargs = dict(kwargs or {})
    spec = FACTORY_ALIASES.get(spec, spec)
    if spec == "scripted":
        from franka_sim.policies import make_policy

        return partial(make_policy, **kwargs)
    if spec.startswith("remote:"):
        from franka_sim.dagger.remote import remote_factory

        return remote_factory(spec[len("remote:"):], **kwargs)
    module, sep, name = spec.partition(":")
    if not sep:
        raise ValueError(
            f"policy must be 'scripted', one of {sorted(FACTORY_ALIASES)}, 'remote:ws://...' or "
            f"'module.path:factory', got {spec!r}"
        )
    return partial(getattr(importlib.import_module(module), name), **kwargs)
