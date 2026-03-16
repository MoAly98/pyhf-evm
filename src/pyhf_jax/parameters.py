from __future__ import annotations

import evermore as evm
from evermore.parameters.transform import MinuitTransform

from pyhf_jax.workspace import ParameterConfig

# Default parameter config per modifier type
_MODIFIER_DEFAULTS: dict[str, dict] = {
    "normfactor": {"init": 1.0, "bounds": (0.0, 10.0), "constrained": False},
    "normsys": {"init": 0.0, "bounds": (-5.0, 5.0), "constrained": True},
    "histosys": {"init": 0.0, "bounds": (-5.0, 5.0), "constrained": True},
    "lumi": {"init": 0.0, "bounds": (-5.0, 5.0), "constrained": True},
}


class ParameterRegistry:
    """Registry that creates and deduplicates parameters by name.

    Parameters with the same name are shared (same object), ensuring
    modifiers across samples/channels that reference the same systematic
    share a single parameter.
    """

    def __init__(self) -> None:
        self._parameters: dict[str, evm.Parameter | evm.NormalParameter] = {}
        self._modifier_types: dict[str, str] = {}

    def get_or_create(
        self,
        name: str,
        modifier_type: str,
        param_config: ParameterConfig | None = None,
    ) -> evm.Parameter | evm.NormalParameter:
        """Get an existing parameter or create a new one.

        If a parameter with the given name already exists, returns it
        (ensuring sharing). Otherwise creates a new Parameter or
        NormalParameter based on the modifier type.
        """
        if name in self._parameters:
            return self._parameters[name]

        defaults = _MODIFIER_DEFAULTS[modifier_type]
        init = defaults["init"]
        lower, upper = defaults["bounds"]
        frozen = False

        if param_config is not None:
            if param_config.inits is not None:
                init = param_config.inits[0]
            if param_config.bounds is not None:
                lower, upper = param_config.bounds[0]
            frozen = param_config.fixed

        transform = MinuitTransform()

        if defaults["constrained"]:
            param = evm.NormalParameter(
                value=init,
                name=name,
                lower=lower,
                upper=upper,
                frozen=frozen,
                transform=transform,
            )
        else:
            param = evm.Parameter(
                value=init,
                name=name,
                lower=lower,
                upper=upper,
                frozen=frozen,
                transform=transform,
            )

        self._parameters[name] = param
        self._modifier_types[name] = modifier_type
        return param

    @property
    def all_parameters(self) -> dict[str, evm.Parameter | evm.NormalParameter]:
        """Return a copy of all registered parameters."""
        return dict(self._parameters)

    @property
    def modifier_types(self) -> dict[str, str]:
        """Return a copy of all parameter modifier types."""
        return dict(self._modifier_types)
