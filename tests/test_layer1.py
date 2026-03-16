from __future__ import annotations

import evermore as evm
import jax.numpy as jnp
import pytest
from evermore.binned.staterror import StatErrors
from flax import nnx

from pyhf_jax.modifiers import (
    HistoSys,
    Lumi,
    NormFactor,
    NormSys,
    StatError,
)


# -- Modifier recipe tests --


class TestNormFactorRecipe:
    def test_build_at_init_is_identity(self):
        param = evm.Parameter(value=1.0, name="mu", lower=0.0, upper=10.0)
        recipe = NormFactor(param)
        nominal = jnp.array([12.0, 11.0])

        mod = recipe.build(nominal)
        result = mod(nominal)

        assert result == pytest.approx([12.0, 11.0])

    def test_build_scales_by_parameter_value(self):
        param = evm.Parameter(value=2.0, name="mu", lower=0.0, upper=10.0)
        recipe = NormFactor(param)
        nominal = jnp.array([10.0, 20.0])

        mod = recipe.build(nominal)
        result = mod(nominal)

        assert result == pytest.approx([20.0, 40.0])

    def test_is_nnx_module(self):
        param = evm.Parameter(value=1.0, name="mu", lower=0.0, upper=10.0)
        recipe = NormFactor(param)

        assert isinstance(recipe, nnx.Module)

    def test_parameter_discoverable_by_nnx(self):
        """NNX can find the parameter inside the recipe via split."""
        param = evm.Parameter(value=1.0, name="mu", lower=0.0, upper=10.0)
        recipe = NormFactor(param)

        graphdef, state = nnx.split(recipe)
        flat = nnx.state(recipe)
        # Should have at least one leaf (the parameter value)
        assert len(jax.tree.leaves(flat)) > 0


class TestNormSysRecipe:
    def test_build_at_init_is_identity(self):
        param = evm.NormalParameter(value=0.0, name="alpha", lower=-5.0, upper=5.0)
        recipe = NormSys(param, lo=0.9, hi=1.1)
        nominal = jnp.array([100.0])

        mod = recipe.build(nominal)
        result = mod(nominal)

        assert result == pytest.approx([100.0])

    def test_is_nnx_module(self):
        param = evm.NormalParameter(value=0.0, name="alpha", lower=-5.0, upper=5.0)
        recipe = NormSys(param, lo=0.9, hi=1.1)

        assert isinstance(recipe, nnx.Module)


class TestHistoSysRecipe:
    def test_build_at_init_is_identity(self):
        param = evm.NormalParameter(value=0.0, name="alpha", lower=-5.0, upper=5.0)
        recipe = HistoSys(
            param,
            lo_data=[45.0, 57.0],
            hi_data=[55.0, 47.0],
        )
        nominal = jnp.array([50.0, 52.0])

        mod = recipe.build(nominal)
        result = mod(nominal)

        assert result == pytest.approx([50.0, 52.0])

    def test_is_nnx_module(self):
        param = evm.NormalParameter(value=0.0, name="alpha", lower=-5.0, upper=5.0)
        recipe = HistoSys(param, lo_data=[45.0, 57.0], hi_data=[55.0, 47.0])

        assert isinstance(recipe, nnx.Module)


class TestStatErrorRecipe:
    def test_build_at_init_is_identity(self):
        recipe = StatError(uncertainties=[7.0, 10.0], nominal=[50.0, 52.0])
        nominal = jnp.array([50.0, 52.0])

        mod = recipe.build(nominal)
        result = mod(nominal)

        assert result == pytest.approx([50.0, 52.0], rel=1e-5)

    def test_wraps_staterrors_instance(self):
        recipe = StatError(uncertainties=[7.0, 10.0], nominal=[50.0, 52.0])

        assert isinstance(recipe._staterror, StatErrors)

    def test_is_nnx_module(self):
        recipe = StatError(uncertainties=[7.0, 10.0], nominal=[50.0, 52.0])

        assert isinstance(recipe, nnx.Module)


class TestLumiRecipe:
    def test_build_at_init_is_identity(self):
        param = evm.NormalParameter(value=0.0, name="lumi", lower=-5.0, upper=5.0)
        recipe = Lumi(param, kappa=1.05)
        nominal = jnp.array([100.0])

        mod = recipe.build(nominal)
        result = mod(nominal)

        assert result == pytest.approx([100.0])

    def test_is_nnx_module(self):
        param = evm.NormalParameter(value=0.0, name="lumi", lower=-5.0, upper=5.0)
        recipe = Lumi(param, kappa=1.05)

        assert isinstance(recipe, nnx.Module)


# -- Sample tests --


class TestSample:
    def test_unmodified_sample_returns_nominal(self):
        from pyhf_jax.components import Sample

        sample = Sample("bkg", nominal=[50.0, 52.0], modifiers=[])

        result = sample.expected()

        assert result == pytest.approx([50.0, 52.0])

    def test_normfactor_sample_at_init(self):
        from pyhf_jax.components import Sample

        mu = evm.Parameter(value=1.0, name="mu", lower=0.0, upper=10.0)
        sample = Sample("sig", nominal=[12.0, 11.0], modifiers=[NormFactor(mu)])

        result = sample.expected()

        assert result == pytest.approx([12.0, 11.0])

    def test_normfactor_sample_at_mu_2(self):
        from pyhf_jax.components import Sample

        mu = evm.Parameter(value=2.0, name="mu", lower=0.0, upper=10.0)
        sample = Sample("sig", nominal=[12.0, 11.0], modifiers=[NormFactor(mu)])

        result = sample.expected()

        assert result == pytest.approx([24.0, 22.0])

    def test_composed_modifiers(self):
        """histosys + normfactor composed on one sample."""
        from pyhf_jax.components import Sample

        alpha = evm.NormalParameter(value=0.0, name="alpha", lower=-5.0, upper=5.0)
        mu = evm.Parameter(value=1.0, name="mu", lower=0.0, upper=10.0)
        sample = Sample(
            "sig",
            nominal=[50.0, 52.0],
            modifiers=[
                HistoSys(alpha, lo_data=[45.0, 57.0], hi_data=[55.0, 47.0]),
                NormFactor(mu),
            ],
        )

        # At init, both are identity
        result = sample.expected()

        assert result == pytest.approx([50.0, 52.0])

    def test_is_nnx_module(self):
        from pyhf_jax.components import Sample

        sample = Sample("bkg", nominal=[50.0], modifiers=[])

        assert isinstance(sample, nnx.Module)

    def test_parameter_discoverable_through_sample(self):
        """NNX can discover parameters inside modifier recipes on a Sample."""
        from pyhf_jax.components import Sample

        mu = evm.Parameter(value=1.0, name="mu", lower=0.0, upper=10.0)
        sample = Sample("sig", nominal=[12.0], modifiers=[NormFactor(mu)])

        flat = nnx.state(sample)
        leaves = jax.tree.leaves(flat)
        # Should find mu's value among the leaves
        assert any(float(leaf) == pytest.approx(1.0) for leaf in leaves)


# -- Channel tests --


class TestChannel:
    def test_single_sample_channel(self):
        from pyhf_jax.components import Channel, Sample

        bkg = Sample("bkg", nominal=[50.0, 52.0], modifiers=[])
        ch = Channel("ch", samples=[bkg])

        result = ch.expected()

        assert result == pytest.approx([50.0, 52.0])

    def test_two_sample_channel_sums_expectations(self):
        from pyhf_jax.components import Channel, Sample

        mu = evm.Parameter(value=1.0, name="mu", lower=0.0, upper=10.0)
        sig = Sample("sig", nominal=[12.0, 11.0], modifiers=[NormFactor(mu)])
        bkg = Sample("bkg", nominal=[50.0, 52.0], modifiers=[])
        ch = Channel("ch", samples=[sig, bkg])

        result = ch.expected()

        # sig*1 + bkg = [62, 63]
        assert result == pytest.approx([62.0, 63.0])

    def test_nbins(self):
        from pyhf_jax.components import Channel, Sample

        bkg = Sample("bkg", nominal=[50.0, 52.0], modifiers=[])
        ch = Channel("ch", samples=[bkg])

        assert ch.nbins == 2

    def test_is_nnx_module(self):
        from pyhf_jax.components import Channel, Sample

        bkg = Sample("bkg", nominal=[50.0], modifiers=[])
        ch = Channel("ch", samples=[bkg])

        assert isinstance(ch, nnx.Module)


# -- Model tests --


class TestModel:
    def test_expected_data_single_channel(self):
        from pyhf_jax.components import Channel, Model, Sample

        mu = evm.Parameter(value=1.0, name="mu", lower=0.0, upper=10.0)
        sig = Sample("sig", nominal=[12.0, 11.0], modifiers=[NormFactor(mu)])
        bkg = Sample("bkg", nominal=[50.0, 52.0], modifiers=[])
        ch = Channel("ch", samples=[sig, bkg])
        model = Model(
            channels=[ch],
            observations={"ch": [60.0, 62.0]},
        )

        result = model.expected_data()

        assert result == pytest.approx([62.0, 63.0])

    def test_expected_data_multichannel_sorted(self):
        """Channels sorted alphabetically in output."""
        from pyhf_jax.components import Channel, Model, Sample

        mu = evm.Parameter(value=1.0, name="mu", lower=0.0, upper=10.0)
        jes = evm.NormalParameter(value=0.0, name="jes", lower=-5.0, upper=5.0)

        sig = Sample(
            "sig",
            nominal=[20.0],
            modifiers=[NormFactor(mu), NormSys(jes, lo=0.9, hi=1.1)],
        )
        bkg_sr = Sample(
            "bkg", nominal=[100.0], modifiers=[NormSys(jes, lo=0.95, hi=1.05)]
        )
        bkg_cr = Sample(
            "bkg", nominal=[500.0], modifiers=[NormSys(jes, lo=0.95, hi=1.05)]
        )

        sr = Channel("sr", samples=[sig, bkg_sr])
        cr = Channel("cr", samples=[bkg_cr])

        model = Model(
            channels=[sr, cr],
            observations={"sr": [120.0], "cr": [500.0]},
        )

        result = model.expected_data()

        # Alphabetical: cr first (500), then sr (20+100=120)
        assert result == pytest.approx([500.0, 120.0])

    def test_observation(self):
        from pyhf_jax.components import Channel, Model, Sample

        bkg = Sample("bkg", nominal=[50.0, 52.0], modifiers=[])
        ch = Channel("ch", samples=[bkg])
        model = Model(channels=[ch], observations={"ch": [60.0, 62.0]})

        assert model.observation == pytest.approx([60.0, 62.0])

    def test_log_prob_returns_scalar(self):
        from pyhf_jax.components import Channel, Model, Sample

        mu = evm.Parameter(value=1.0, name="mu", lower=0.0, upper=10.0)
        sig = Sample("sig", nominal=[12.0, 11.0], modifiers=[NormFactor(mu)])
        bkg = Sample("bkg", nominal=[50.0, 52.0], modifiers=[])
        ch = Channel("ch", samples=[sig, bkg])
        model = Model(channels=[ch], observations={"ch": [60.0, 62.0]})

        ll = model.log_prob(model.observation)

        assert ll.shape == ()
        assert jnp.isfinite(ll)

    def test_log_prob_with_constraint(self):
        """NormalParameter contributes a constraint term to log_prob."""
        from pyhf_jax.components import Channel, Model, Sample

        alpha = evm.NormalParameter(value=0.0, name="alpha", lower=-5.0, upper=5.0)
        bkg = Sample(
            "bkg",
            nominal=[50.0, 52.0],
            modifiers=[HistoSys(alpha, lo_data=[45.0, 57.0], hi_data=[55.0, 47.0])],
        )
        mu = evm.Parameter(value=1.0, name="mu", lower=0.0, upper=10.0)
        sig = Sample("sig", nominal=[12.0, 11.0], modifiers=[NormFactor(mu)])
        ch = Channel("ch", samples=[bkg, sig])
        model = Model(channels=[ch], observations={"ch": [60.0, 62.0]})

        # At init, constraint is at maximum (alpha=0 for Normal prior)
        ll_at_init = model.log_prob(model.observation)

        # Shift alpha away from 0 — constraint penalty should reduce log_prob
        alpha.set_value(jnp.array(2.0))
        ll_shifted = model.log_prob(model.observation)

        assert float(ll_at_init) > float(ll_shifted)

    def test_parameter_sharing_across_channels(self):
        """Same parameter object shared across channels is seen once by NNX."""
        from pyhf_jax.components import Channel, Model, Sample

        jes = evm.NormalParameter(value=0.0, name="jes", lower=-5.0, upper=5.0)
        s1 = Sample("bkg", nominal=[100.0], modifiers=[NormSys(jes, lo=0.95, hi=1.05)])
        s2 = Sample("bkg", nominal=[500.0], modifiers=[NormSys(jes, lo=0.95, hi=1.05)])
        sr = Channel("sr", samples=[s1])
        cr = Channel("cr", samples=[s2])
        model = Model(
            channels=[sr, cr],
            observations={"sr": [100.0], "cr": [500.0]},
        )

        # Mutate jes once — both channels should see the change
        jes.set_value(jnp.array(1.0))
        expected = model.expected_data()

        # Both channels should be affected (not just one)
        # At jes=0, expected = [500, 100]. At jes=1, both scale up.
        assert expected[0] != pytest.approx(500.0)
        assert expected[1] != pytest.approx(100.0)

    def test_jit_expected_data(self):
        from pyhf_jax.components import Channel, Model, Sample

        mu = evm.Parameter(value=1.0, name="mu", lower=0.0, upper=10.0)
        sig = Sample("sig", nominal=[12.0, 11.0], modifiers=[NormFactor(mu)])
        bkg = Sample("bkg", nominal=[50.0, 52.0], modifiers=[])
        ch = Channel("ch", samples=[sig, bkg])
        model = Model(channels=[ch], observations={"ch": [60.0, 62.0]})

        jitted = nnx.jit(Model.expected_data)
        result = jitted(model)

        assert result == pytest.approx([62.0, 63.0])

    def test_is_nnx_module(self):
        from pyhf_jax.components import Channel, Model, Sample

        bkg = Sample("bkg", nominal=[50.0], modifiers=[])
        ch = Channel("ch", samples=[bkg])
        model = Model(channels=[ch], observations={"ch": [50.0]})

        assert isinstance(model, nnx.Module)


# -- HistFactoryModel still works (regression) --


class TestHistFactoryModelRegression:
    """Existing HistFactoryModel API must still work after refactoring."""

    def test_expected_data_normfactor(self):
        from pyhf_jax.model import HistFactoryModel
        from pyhf_jax.workspace import load_workspace

        spec = {
            "channels": [
                {
                    "name": "ch",
                    "samples": [
                        {
                            "name": "sig",
                            "data": [12.0, 11.0],
                            "modifiers": [
                                {"name": "mu", "type": "normfactor", "data": None}
                            ],
                        },
                        {
                            "name": "bkg",
                            "data": [50.0, 52.0],
                            "modifiers": [],
                        },
                    ],
                }
            ],
            "observations": [{"name": "ch", "data": [60.0, 62.0]}],
            "measurements": [
                {"name": "m", "config": {"poi": "mu", "parameters": []}}
            ],
            "version": "1.0.0",
        }
        ws = load_workspace(spec)
        model = HistFactoryModel(ws)

        assert model.expected_data() == pytest.approx([62.0, 63.0])
        assert model.observation == pytest.approx([60.0, 62.0])
        assert model.config.par_names == ["mu"]

    def test_log_prob_is_finite(self):
        from pyhf_jax.model import HistFactoryModel
        from pyhf_jax.workspace import load_workspace

        spec = {
            "channels": [
                {
                    "name": "ch",
                    "samples": [
                        {
                            "name": "sig",
                            "data": [12.0, 11.0],
                            "modifiers": [
                                {"name": "mu", "type": "normfactor", "data": None}
                            ],
                        },
                        {
                            "name": "bkg",
                            "data": [50.0, 52.0],
                            "modifiers": [],
                        },
                    ],
                }
            ],
            "observations": [{"name": "ch", "data": [60.0, 62.0]}],
            "measurements": [
                {"name": "m", "config": {"poi": "mu", "parameters": []}}
            ],
            "version": "1.0.0",
        }
        ws = load_workspace(spec)
        model = HistFactoryModel(ws)

        ll = model.log_prob(model.observation)
        assert jnp.isfinite(ll)


# Needed for jax.tree.leaves in the discovery tests
import jax
