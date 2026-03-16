from __future__ import annotations

import jax.numpy as jnp
import pytest

import evermore as evm

from pyhf_jax.parameters import ParameterRegistry
from pyhf_jax.workspace import ParameterConfig


class TestParameterRegistryCreation:
    def test_creates_unconstrained_parameter_for_normfactor(self):
        reg = ParameterRegistry()
        param = reg.get_or_create("mu", "normfactor")
        assert isinstance(param, evm.Parameter)
        assert not isinstance(param, evm.NormalParameter)
        assert float(param.get_value()) == pytest.approx(1.0)

    def test_creates_constrained_parameter_for_normsys(self):
        reg = ParameterRegistry()
        param = reg.get_or_create("syst", "normsys")
        assert isinstance(param, evm.NormalParameter)
        assert float(param.get_value()) == pytest.approx(0.0)

    def test_creates_constrained_parameter_for_histosys(self):
        reg = ParameterRegistry()
        param = reg.get_or_create("syst", "histosys")
        assert isinstance(param, evm.NormalParameter)
        assert float(param.get_value()) == pytest.approx(0.0)

    def test_creates_constrained_parameter_for_lumi(self):
        reg = ParameterRegistry()
        param = reg.get_or_create("lumi", "lumi")
        assert isinstance(param, evm.NormalParameter)
        assert float(param.get_value()) == pytest.approx(0.0)

    def test_parameter_has_name_metadata(self):
        reg = ParameterRegistry()
        param = reg.get_or_create("mu", "normfactor")
        assert param.name == "mu"


class TestParameterSharing:
    def test_same_name_returns_same_object(self):
        reg = ParameterRegistry()
        p1 = reg.get_or_create("jes", "normsys")
        p2 = reg.get_or_create("jes", "normsys")
        assert p1 is p2

    def test_different_names_return_different_objects(self):
        reg = ParameterRegistry()
        p1 = reg.get_or_create("jes", "normsys")
        p2 = reg.get_or_create("jer", "normsys")
        assert p1 is not p2

    def test_all_parameters_returns_all_created(self):
        reg = ParameterRegistry()
        reg.get_or_create("mu", "normfactor")
        reg.get_or_create("jes", "normsys")
        reg.get_or_create("syst", "histosys")
        assert set(reg.all_parameters.keys()) == {"mu", "jes", "syst"}


class TestParameterConfigOverrides:
    def test_custom_init_value(self):
        reg = ParameterRegistry()
        config = ParameterConfig(name="mu", inits=[2.0])
        param = reg.get_or_create("mu", "normfactor", param_config=config)
        assert float(param.get_value()) == pytest.approx(2.0)

    def test_custom_bounds(self):
        reg = ParameterRegistry()
        config = ParameterConfig(name="mu", bounds=[[0.5, 5.0]])
        param = reg.get_or_create("mu", "normfactor", param_config=config)
        assert float(param.lower) == pytest.approx(0.5)
        assert float(param.upper) == pytest.approx(5.0)

    def test_frozen_parameter(self):
        reg = ParameterRegistry()
        config = ParameterConfig(name="mu", fixed=True)
        param = reg.get_or_create("mu", "normfactor", param_config=config)
        assert param.frozen is True

    def test_defaults_without_config(self):
        reg = ParameterRegistry()
        param = reg.get_or_create("mu", "normfactor")
        assert float(param.lower) == pytest.approx(0.0)
        assert float(param.upper) == pytest.approx(10.0)
        assert param.frozen is False

    def test_normsys_default_bounds(self):
        reg = ParameterRegistry()
        param = reg.get_or_create("syst", "normsys")
        assert float(param.lower) == pytest.approx(-5.0)
        assert float(param.upper) == pytest.approx(5.0)

    def test_constrained_parameter_has_prior(self):
        reg = ParameterRegistry()
        param = reg.get_or_create("syst", "normsys")
        assert param.prior is not None

    def test_unconstrained_parameter_has_no_prior(self):
        reg = ParameterRegistry()
        param = reg.get_or_create("mu", "normfactor")
        assert param.prior is None
