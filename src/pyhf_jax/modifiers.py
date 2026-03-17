from __future__ import annotations

from typing import Any

import evermore as evm
import jax
import jax.numpy as jnp
from evermore.binned.modifier import ModifierBase
from evermore.binned.staterror import StatErrors
from flax import nnx

SUPPORTED_MODIFIERS = frozenset(
    {"normfactor", "normsys", "histosys", "staterror", "lumi"}
)
STUBBED_MODIFIERS = frozenset({"shapesys", "shapefactor"})


# -- Modifier recipe classes --


class NormFactor(nnx.Module):
    """Multiplicative scale modifier driven by an unconstrained parameter."""

    def __init__(self, param: evm.Parameter) -> None:
        self.param = param

    def build(self, nominal: jax.Array) -> ModifierBase:
        return self.param.scale()


class NormSys(nnx.Module):
    """Log-asymmetric scale modifier driven by a constrained parameter."""

    def __init__(self, param: evm.NormalParameter, *, lo: float, hi: float) -> None:
        self.param = param
        self.lo = lo
        self.hi = hi

    def build(self, nominal: jax.Array) -> ModifierBase:
        return self.param.scale_log_asymmetric(
            up=jnp.array(self.hi),
            down=jnp.array(self.lo),
        )


class HistoSys(nnx.Module):
    """Template morphing modifier driven by a constrained parameter."""

    def __init__(
        self,
        param: evm.NormalParameter,
        *,
        lo_data: list[float],
        hi_data: list[float],
    ) -> None:
        self.param = param
        self.lo_data = lo_data
        self.hi_data = hi_data

    def build(self, nominal: jax.Array) -> ModifierBase:
        return self.param.morphing(
            up_template=jnp.array(self.hi_data),
            down_template=jnp.array(self.lo_data),
        )


class StatError(nnx.Module):
    """Per-bin statistical uncertainty modifier with internal parameters."""

    def __init__(self, *, uncertainties: list[float], nominal: list[float]) -> None:
        self._staterror = StatErrors(
            hist=jnp.array(nominal),
            variance=jnp.array(uncertainties) ** 2,
        )

    def build(self, nominal: jax.Array) -> ModifierBase:
        return self._staterror


class Lumi(nnx.Module):
    """Log-symmetric scale modifier for luminosity uncertainty."""

    def __init__(self, param: evm.NormalParameter, *, kappa: float) -> None:
        self.param = param
        self.kappa = kappa

    def build(self, nominal: jax.Array) -> ModifierBase:
        return self.param.scale_log_symmetric(kappa=jnp.array(self.kappa))


def build_modifier(
    modifier_type: str,
    param: evm.Parameter | evm.NormalParameter | None,
    data: Any,
    nominal: jnp.ndarray,
    *,
    lumi_kappa: float | None = None,
) -> ModifierBase:
    """Build an evermore modifier from a pyhf modifier specification.

    Args:
        modifier_type: pyhf modifier type string.
        param: The evermore parameter driving this modifier.
            None for staterror (which creates its own internal parameters).
        data: Modifier-specific data from the workspace spec.
        nominal: Nominal histogram for this sample.
        lumi_kappa: Scale factor for lumi modifier (1 + relative uncertainty).

    Returns:
        An evermore ModifierBase instance.

    Raises:
        NotImplementedError: For stubbed modifier types.
        ValueError: For unknown modifier types.
    """
    if modifier_type in STUBBED_MODIFIERS:
        msg = f"{modifier_type} is not yet implemented"
        raise NotImplementedError(msg)

    if modifier_type == "normfactor":
        return param.scale()

    if modifier_type == "normsys":
        return param.scale_log_asymmetric(
            up=jnp.array(data["hi"]),
            down=jnp.array(data["lo"]),
        )

    if modifier_type == "histosys":
        return param.morphing(
            up_template=jnp.array(data["hi_data"]),
            down_template=jnp.array(data["lo_data"]),
        )

    if modifier_type == "staterror":
        uncertainties = jnp.array(data)
        return StatErrors(hist=nominal, variance=uncertainties**2)

    if modifier_type == "lumi":
        if lumi_kappa is None:
            msg = "lumi modifier requires lumi_kappa"
            raise ValueError(msg)
        return param.scale_log_symmetric(kappa=jnp.array(lumi_kappa))

    msg = f"Unknown modifier type: {modifier_type}"
    raise ValueError(msg)


def compute_log_prob(model: nnx.Module, observed: jax.Array) -> jax.Array:
    """Compute total log-probability (Poisson main term + constraint terms).

    Sums constraint log-probs leaf-by-leaf to avoid shape broadcasting issues
    with ``evm.util.sum_over_leaves`` when leaves have mixed shapes.

    Args:
        model: An nnx.Module with an ``expected_data()`` method and evermore
            constrained parameters discoverable via ``evm.loss.get_log_probs``.
        observed: Observed event counts.

    Returns:
        Scalar log-probability.
    """
    expected = model.expected_data()
    main_ll = evm.pdf.PoissonContinuous(expected).log_prob(observed).sum()
    constraints = jax.tree.map(jnp.sum, evm.loss.get_log_probs(model))
    constraint_ll = evm.util.sum_over_leaves(constraints)
    return main_ll + constraint_ll
