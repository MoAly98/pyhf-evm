from __future__ import annotations

import evermore as evm
import jax
import jax.numpy as jnp
from flax import nnx

from pyhf_jax.modifiers import (
    HistoSys,
    Lumi,
    NormFactor,
    NormSys,
    StatError,
)

# Re-export modifier recipes for convenience
__all__ = [
    "Channel",
    "HistoSys",
    "Lumi",
    "Model",
    "NormFactor",
    "NormSys",
    "Sample",
    "StatError",
]

# Union of all recipe types for type annotations
ModifierRecipe = NormFactor | NormSys | HistoSys | StatError | Lumi


class Sample(nnx.Module):
    """A named sample with nominal data and modifier recipes.

    Each modifier recipe is an nnx.Module holding a parameter reference,
    so NNX can discover parameters by traversing the module tree.
    """

    def __init__(
        self,
        name: str,
        nominal: list[float] | jax.Array,
        modifiers: list[ModifierRecipe],
    ) -> None:
        self.name = name
        self.nominal = nnx.data(jnp.array(nominal))
        self.modifiers = nnx.List(modifiers)

    def expected(self) -> jax.Array:
        """Compute modified expectation for this sample."""
        nominal = self.nominal
        if not self.modifiers:
            return nominal

        mods = [m.build(nominal) for m in self.modifiers]
        composed = mods[0]
        for m in mods[1:]:
            composed = composed @ m
        return composed(nominal)


class Channel(nnx.Module):
    """A named channel containing one or more samples.

    The channel expectation is the sum of sample expectations.
    """

    def __init__(self, name: str, samples: list[Sample]) -> None:
        self.name = name
        self.samples = nnx.List(samples)

    @property
    def nbins(self) -> int:
        return len(self.samples[0].nominal)

    def expected(self) -> jax.Array:
        """Sum sample expectations to get channel expectation."""
        result = self.samples[0].expected()
        for s in self.samples[1:]:
            result = result + s.expected()
        return result


class Model(nnx.Module):
    """Top-level HistFactory model composed from channels.

    Channels are sorted alphabetically. Provides expected_data(),
    log_prob(), and observation for downstream use.
    """

    def __init__(
        self,
        channels: list[Channel],
        observations: dict[str, list[float] | jax.Array],
        *,
        poi: str | None = None,
    ) -> None:
        # Sort channels alphabetically (HistFactory convention)
        self.channels = nnx.List(sorted(channels, key=lambda c: c.name))
        self._channel_names: list[str] = [c.name for c in self.channels]
        self._poi_name = poi
        self._observation: jax.Array = nnx.data(
            jnp.concatenate(
                [jnp.array(observations[name]) for name in self._channel_names]
            )
        )

    def expected_data(self) -> jax.Array:
        """Compute expected event rates across all channels."""
        return jnp.concatenate(
            [ch.expected() for ch in self.channels]
        )

    def log_prob(self, observed: jax.Array) -> jax.Array:
        """Compute the total log-probability (main + constraints)."""
        expected = self.expected_data()
        main_ll = evm.pdf.PoissonContinuous(expected).log_prob(observed).sum()
        constraint_ll = evm.util.sum_over_leaves(evm.loss.get_log_probs(self))
        return main_ll + constraint_ll

    @property
    def observation(self) -> jax.Array:
        """Observation data, ordered by sorted channel names."""
        return self._observation
