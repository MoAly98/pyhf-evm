from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest
from flax import nnx

import pyhf

from pyhf_jax.model import HistFactoryModel
from pyhf_jax.workspace import load_workspace


@pytest.fixture()
def normfactor_only_spec():
    """Signal with normfactor, background with no modifiers."""
    return {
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


@pytest.fixture()
def correlated_background_spec():
    """Matches pyhf.simplemodels.correlated_background layout."""
    return {
        "channels": [
            {
                "name": "single_channel",
                "samples": [
                    {
                        "name": "background",
                        "data": [50.0, 52.0],
                        "modifiers": [
                            {
                                "name": "correlated_bkg_uncertainty",
                                "type": "histosys",
                                "data": {
                                    "lo_data": [45.0, 57.0],
                                    "hi_data": [55.0, 47.0],
                                },
                            }
                        ],
                    },
                    {
                        "name": "signal",
                        "data": [12.0, 11.0],
                        "modifiers": [
                            {"name": "mu", "type": "normfactor", "data": None}
                        ],
                    },
                ],
            }
        ],
        "observations": [{"name": "single_channel", "data": [60.0, 62.0]}],
        "measurements": [
            {"name": "m", "config": {"poi": "mu", "parameters": []}}
        ],
        "version": "1.0.0",
    }


@pytest.fixture()
def multichannel_shared_normsys_spec():
    """Two channels sharing a normsys parameter."""
    return {
        "channels": [
            {
                "name": "sr",
                "samples": [
                    {
                        "name": "sig",
                        "data": [20.0],
                        "modifiers": [
                            {"name": "mu", "type": "normfactor", "data": None},
                            {
                                "name": "jes",
                                "type": "normsys",
                                "data": {"lo": 0.9, "hi": 1.1},
                            },
                        ],
                    },
                    {
                        "name": "bkg",
                        "data": [100.0],
                        "modifiers": [
                            {
                                "name": "jes",
                                "type": "normsys",
                                "data": {"lo": 0.95, "hi": 1.05},
                            }
                        ],
                    },
                ],
            },
            {
                "name": "cr",
                "samples": [
                    {
                        "name": "bkg",
                        "data": [500.0],
                        "modifiers": [
                            {
                                "name": "jes",
                                "type": "normsys",
                                "data": {"lo": 0.95, "hi": 1.05},
                            }
                        ],
                    }
                ],
            },
        ],
        "observations": [
            {"name": "sr", "data": [120.0]},
            {"name": "cr", "data": [500.0]},
        ],
        "measurements": [
            {"name": "m", "config": {"poi": "mu", "parameters": []}}
        ],
        "version": "1.0.0",
    }


@pytest.fixture()
def staterror_spec():
    """Background with staterror uncertainties."""
    return {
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
                        "modifiers": [
                            {
                                "name": "bkg_stat",
                                "type": "staterror",
                                "data": [7.0, 10.0],
                            }
                        ],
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


class TestNormfactorOnlyModel:
    """Normfactor is a Linear effect — exact match at all parameter values."""

    def test_expected_data_at_mu_1(self, normfactor_only_spec):
        ws = load_workspace(normfactor_only_spec)
        model = HistFactoryModel(ws)
        result = model.expected_data()
        # sig*1 + bkg = [12+50, 11+52] = [62, 63]
        assert result == pytest.approx([62.0, 63.0])

    def test_expected_data_at_mu_0(self, normfactor_only_spec):
        ws = load_workspace(normfactor_only_spec)
        model = HistFactoryModel(ws)
        # Set mu to 0
        model._get_param("mu").set_value(jnp.array(0.0))
        result = model.expected_data()
        # sig*0 + bkg = [0+50, 0+52] = [50, 52]
        assert result == pytest.approx([50.0, 52.0])

    def test_expected_data_at_mu_2(self, normfactor_only_spec):
        ws = load_workspace(normfactor_only_spec)
        model = HistFactoryModel(ws)
        model._get_param("mu").set_value(jnp.array(2.0))
        result = model.expected_data()
        # sig*2 + bkg = [24+50, 22+52] = [74, 74]
        assert result == pytest.approx([74.0, 74.0])

    def test_observation(self, normfactor_only_spec):
        ws = load_workspace(normfactor_only_spec)
        model = HistFactoryModel(ws)
        assert model.observation == pytest.approx([60.0, 62.0])


class TestCorrelatedBackgroundModel:
    """Histosys + normfactor. At init (alpha=0, mu=1) should be identity."""

    def test_expected_data_at_init(self, correlated_background_spec):
        ws = load_workspace(correlated_background_spec)
        model = HistFactoryModel(ws)
        result = model.expected_data()
        # At init: histosys alpha=0 is identity, normfactor mu=1 is identity
        # background + signal = [50+12, 52+11] = [62, 63]
        assert result == pytest.approx([62.0, 63.0])


class TestMultichannelSharedNormsys:
    """Two channels with a shared normsys "jes" parameter."""

    def test_expected_data_at_init(self, multichannel_shared_normsys_spec):
        ws = load_workspace(multichannel_shared_normsys_spec)
        model = HistFactoryModel(ws)
        result = model.expected_data()
        # Channels sorted alphabetically: cr first, then sr
        # cr: bkg=500 (normsys at 0 = identity) → 500
        # sr: sig=20 (normfactor=1, normsys=identity) + bkg=100 (normsys=identity) → 120
        assert result == pytest.approx([500.0, 120.0])

    def test_jes_parameter_is_shared(self, multichannel_shared_normsys_spec):
        ws = load_workspace(multichannel_shared_normsys_spec)
        model = HistFactoryModel(ws)
        jes = model._get_param("jes")
        # Verify it's a single NormalParameter object
        assert jes is not None
        assert float(jes.get_value()) == pytest.approx(0.0)

    def test_channels_ordered_alphabetically(self, multichannel_shared_normsys_spec):
        ws = load_workspace(multichannel_shared_normsys_spec)
        model = HistFactoryModel(ws)
        assert model._channel_names == ["cr", "sr"]


class TestStaterrorModel:
    def test_expected_data_at_init(self, staterror_spec):
        ws = load_workspace(staterror_spec)
        model = HistFactoryModel(ws)
        result = model.expected_data()
        # At init, staterror NormalParameter=0 → identity
        # sig*1 + bkg = [62, 63]
        assert result == pytest.approx([62.0, 63.0], rel=1e-5)


class TestLogProb:
    def test_returns_scalar(self, normfactor_only_spec):
        ws = load_workspace(normfactor_only_spec)
        model = HistFactoryModel(ws)
        ll = model.log_prob(model.observation)
        assert ll.shape == ()

    def test_value_is_finite(self, normfactor_only_spec):
        ws = load_workspace(normfactor_only_spec)
        model = HistFactoryModel(ws)
        ll = model.log_prob(model.observation)
        assert jnp.isfinite(ll)

    def test_higher_logprob_at_better_data_match(self, normfactor_only_spec):
        ws = load_workspace(normfactor_only_spec)
        model = HistFactoryModel(ws)
        # expected at mu=1 is [62, 63]
        ll_close = model.log_prob(jnp.array([62.0, 63.0]))
        ll_far = model.log_prob(jnp.array([200.0, 200.0]))
        assert float(ll_close) > float(ll_far)


class TestJaxCompatibility:
    def test_jit_expected_data(self, normfactor_only_spec):
        ws = load_workspace(normfactor_only_spec)
        model = HistFactoryModel(ws)
        jitted = nnx.jit(HistFactoryModel.expected_data)
        result = jitted(model)
        assert result == pytest.approx([62.0, 63.0])

    def test_jit_log_prob(self, normfactor_only_spec):
        ws = load_workspace(normfactor_only_spec)
        model = HistFactoryModel(ws)
        jitted = nnx.jit(HistFactoryModel.log_prob)
        ll = jitted(model, model.observation)
        assert jnp.isfinite(ll)


def _pyhf_expected_actualdata(spec_dict):
    """Get pyhf's expected_actualdata at suggested_init for a given spec."""
    pyhf_model = pyhf.Model({"channels": spec_dict["channels"]})
    init = pyhf_model.config.suggested_init()
    return pyhf_model.expected_actualdata(init).tolist()


class TestCrossValidationWithPyhf:
    """Compare expected_data at init against pyhf's expected_actualdata."""

    def test_normfactor_only_matches_pyhf(self, normfactor_only_spec):
        pyhf_expected = _pyhf_expected_actualdata(normfactor_only_spec)
        ws = load_workspace(normfactor_only_spec)
        our_model = HistFactoryModel(ws)
        our_expected = our_model.expected_data().tolist()
        assert our_expected == pytest.approx(pyhf_expected, rel=1e-6)

    def test_correlated_background_matches_pyhf(self, correlated_background_spec):
        pyhf_expected = _pyhf_expected_actualdata(correlated_background_spec)
        ws = load_workspace(correlated_background_spec)
        our_model = HistFactoryModel(ws)
        our_expected = our_model.expected_data().tolist()
        assert our_expected == pytest.approx(pyhf_expected, rel=1e-6)

    def test_multichannel_shared_normsys_matches_pyhf(
        self, multichannel_shared_normsys_spec
    ):
        pyhf_expected = _pyhf_expected_actualdata(multichannel_shared_normsys_spec)
        ws = load_workspace(multichannel_shared_normsys_spec)
        our_model = HistFactoryModel(ws)
        our_expected = our_model.expected_data().tolist()
        assert our_expected == pytest.approx(pyhf_expected, rel=1e-6)

    def test_staterror_matches_pyhf_at_init(self, staterror_spec):
        pyhf_expected = _pyhf_expected_actualdata(staterror_spec)
        ws = load_workspace(staterror_spec)
        our_model = HistFactoryModel(ws)
        our_expected = our_model.expected_data().tolist()
        assert our_expected == pytest.approx(pyhf_expected, rel=1e-5)

    def test_pyhf_correlated_background_simplemodel(self):
        """Cross-validate against pyhf.simplemodels.correlated_background."""
        pyhf_model = pyhf.simplemodels.correlated_background(
            signal=[12.0, 11.0],
            bkg=[50.0, 52.0],
            bkg_up=[55.0, 47.0],
            bkg_down=[45.0, 57.0],
        )
        pyhf_expected = pyhf_model.expected_actualdata(
            pyhf_model.config.suggested_init()
        ).tolist()

        # Build same workspace for our model
        spec = {
            "channels": pyhf_model.spec["channels"],
            "observations": [{"name": "single_channel", "data": [60.0, 62.0]}],
            "measurements": [
                {"name": "m", "config": {"poi": "mu", "parameters": []}}
            ],
            "version": "1.0.0",
        }
        ws = load_workspace(spec)
        our_model = HistFactoryModel(ws)
        our_expected = our_model.expected_data().tolist()
        assert our_expected == pytest.approx(pyhf_expected, rel=1e-6)
