from __future__ import annotations

import re
from dataclasses import dataclass

import evermore as evm
import jax
import jax.numpy as jnp
from evermore.binned.staterror import StatErrors
from flax import nnx

from pyhf_jax.config import ModelConfig
from pyhf_jax.modifiers import STUBBED_MODIFIERS, build_modifier
from pyhf_jax.parameters import ParameterRegistry
from pyhf_jax.workspace import (
    ModifierSpec,
    WorkspaceSpec,
    get_measurement,
)


def _sanitize_attr_name(name: str) -> str:
    """Replace non-alphanumeric characters with underscores for attribute names."""
    return re.sub(r"[^a-zA-Z0-9_]", "_", name)


@dataclass(frozen=True)
class _SampleMeta:
    """Static metadata for a sample (no JAX arrays)."""

    channel_name: str
    sample_name: str
    nominal_key: str  # key to look up nominal in _nominals dict
    modifier_specs: tuple[ModifierSpec, ...]


class HistFactoryModel(nnx.Module):
    """JAX-native HistFactory model built from a pyhf workspace spec.

    Uses evermore primitives for modifiers and parameters. Exposes
    expected_data(), log_prob(), and observation for downstream use pyhf-style.
    """

    def __init__(
        self,
        workspace_spec: WorkspaceSpec,
        measurement_name: str | None = None,
        measurement_index: int = 0,
    ) -> None:
        measurement = get_measurement(
            workspace_spec, name=measurement_name, index=measurement_index
        )
        param_config_map = {pc.name: pc for pc in measurement.parameters}

        # Sort channels alphabetically (like pyhf)
        sorted_channels = sorted(workspace_spec.channels, key=lambda c: c.name)
        self._channel_names: list[str] = [c.name for c in sorted_channels]

        # Build parameter registry — walk all modifiers to discover parameters
        registry = ParameterRegistry()
        staterror_instances: dict[str, StatErrors] = {}
        self._lumi_kappa: float | None = None

        # Collect sample metadata (static) and nominals (data) separately
        sample_metas: list[_SampleMeta] = []
        nominals: dict[str, jax.Array] = {}

        for channel in sorted_channels:
            sorted_samples = sorted(channel.samples, key=lambda s: s.name)

            for sample in sorted_samples:
                nominal = jnp.array(sample.nominal_data)
                nominal_key = f"{channel.name}__{sample.name}"
                nominals[nominal_key] = nominal

                for mod_spec in sample.modifiers:
                    if mod_spec.modifier_type in STUBBED_MODIFIERS:
                        continue
                    if mod_spec.modifier_type == "staterror":
                        key = f"{channel.name}__{sample.name}__{mod_spec.name}"
                        staterror_instances[key] = build_modifier(
                            "staterror", None, mod_spec.data, nominal
                        )
                    elif mod_spec.modifier_type == "lumi":
                        pc = param_config_map.get(mod_spec.name)
                        if pc is not None and pc.sigmas is not None:
                            self._lumi_kappa = 1.0 + pc.sigmas[0]
                        registry.get_or_create(
                            mod_spec.name,
                            mod_spec.modifier_type,
                            param_config_map.get(mod_spec.name),
                        )
                    else:
                        registry.get_or_create(
                            mod_spec.name,
                            mod_spec.modifier_type,
                            param_config_map.get(mod_spec.name),
                        )

                sample_metas.append(
                    _SampleMeta(
                        channel_name=channel.name,
                        sample_name=sample.name,
                        nominal_key=nominal_key,
                        modifier_specs=tuple(sample.modifiers),
                    )
                )

        # Static metadata (no JAX arrays)
        self._sample_metas: tuple[_SampleMeta, ...] = tuple(sample_metas)

        # Store nominals as individual nnx-tracked attributes
        self._nominal_keys: list[str] = sorted(nominals.keys())
        for key in self._nominal_keys:
            setattr(self, f"_nom_{_sanitize_attr_name(key)}", nnx.data(nominals[key]))

        # Store parameters as nnx-tracked attributes
        self._param_names: list[str] = sorted(registry.all_parameters.keys())
        for param_name in self._param_names:
            attr = f"_p_{_sanitize_attr_name(param_name)}"
            setattr(self, attr, registry.all_parameters[param_name])

        # Store staterror instances as nnx-tracked attributes
        self._staterror_keys: list[str] = sorted(staterror_instances.keys())
        for key in self._staterror_keys:
            attr = f"_se_{_sanitize_attr_name(key)}"
            setattr(self, attr, staterror_instances[key])

        # Build observation vector (channels in sorted order)
        self._observation: jax.Array = nnx.data(
            jnp.concatenate(
                [
                    jnp.array(workspace_spec.observations[ch_name])
                    for ch_name in self._channel_names
                ]
            )
        )

        self._poi_name: str = measurement.poi

        # Build config for user introspection
        all_params = registry.all_parameters
        unique_samples = sorted({meta.sample_name for meta in self._sample_metas})
        unique_modifiers = sorted(
            {
                (mod.name, mod.modifier_type)
                for meta in self._sample_metas
                for mod in meta.modifier_specs
            }
        )
        channel_nbins = {
            ch_name: len(jnp.array(workspace_spec.observations[ch_name]))
            for ch_name in self._channel_names
        }
        self.config = ModelConfig(
            par_names=self._param_names,
            poi_name=measurement.poi,
            channels=self._channel_names,
            samples=unique_samples,
            modifiers=unique_modifiers,
            channel_nbins=channel_nbins,
            suggested_init={
                name: float(all_params[name].get_value()) for name in self._param_names
            },
            suggested_bounds={
                name: (float(all_params[name].lower), float(all_params[name].upper))
                for name in self._param_names
            },
            suggested_fixed={
                name: bool(all_params[name].frozen) for name in self._param_names
            },
            par_modifier_types=registry.modifier_types,
            par_constrained={
                name: isinstance(all_params[name], evm.NormalParameter)
                for name in self._param_names
            },
        )

    def _get_nominal(self, key: str) -> jax.Array:
        attr = f"_nom_{_sanitize_attr_name(key)}"
        return getattr(self, attr)

    def _get_param(self, name: str) -> evm.Parameter | evm.NormalParameter:
        attr = f"_p_{_sanitize_attr_name(name)}"
        return getattr(self, attr)

    def _get_staterror(self, key: str) -> StatErrors:
        attr = f"_se_{_sanitize_attr_name(key)}"
        return getattr(self, attr)

    def expected_data(self) -> jax.Array:
        """Compute expected event rates across all channels."""
        channel_expectations: dict[str, jax.Array] = {}

        for meta in self._sample_metas:
            nominal = self._get_nominal(meta.nominal_key)
            modifiers_list = []

            for mod_spec in meta.modifier_specs:
                if mod_spec.modifier_type in STUBBED_MODIFIERS:
                    continue

                if mod_spec.modifier_type == "staterror":
                    key = f"{meta.channel_name}__{meta.sample_name}__{mod_spec.name}"
                    modifiers_list.append(self._get_staterror(key))
                elif mod_spec.modifier_type == "lumi":
                    param = self._get_param(mod_spec.name)
                    mod = build_modifier(
                        "lumi",
                        param,
                        mod_spec.data,
                        nominal,
                        lumi_kappa=self._lumi_kappa,
                    )
                    modifiers_list.append(mod)
                else:
                    param = self._get_param(mod_spec.name)
                    mod = build_modifier(
                        mod_spec.modifier_type, param, mod_spec.data, nominal
                    )
                    modifiers_list.append(mod)

            if modifiers_list:
                composed = modifiers_list[0]
                for m in modifiers_list[1:]:
                    composed = composed @ m
                modified = composed(nominal)
            else:
                modified = nominal

            if meta.channel_name in channel_expectations:
                channel_expectations[meta.channel_name] = (
                    channel_expectations[meta.channel_name] + modified
                )
            else:
                channel_expectations[meta.channel_name] = modified

        return jnp.concatenate(
            [channel_expectations[ch_name] for ch_name in self._channel_names]
        )

    def log_prob(self, observed: jax.Array) -> jax.Array:
        """Compute the total log-probability (main + constraints)."""
        expected = self.expected_data()
        main_ll = evm.pdf.PoissonContinuous(expected).log_prob(observed).sum()
        constraint_ll = evm.util.sum_over_leaves(evm.loss.get_log_probs(self))
        return main_ll + constraint_ll

    def reset_parameters(self) -> None:
        """Reset all parameters to their suggested init values."""
        for name, init in self.config.suggested_init().items():
            param = self._get_param(name)
            param.set_raw_value(jnp.array(init))

    @property
    def observation(self) -> jax.Array:
        """Observation data from the workspace, ordered by sorted channel names."""
        return self._observation
