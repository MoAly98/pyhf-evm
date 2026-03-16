from __future__ import annotations

import jax.numpy as jnp
import pytest

from pyhf_jax.config import ModelConfig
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
    """Histosys + normfactor, single channel with 2 bins."""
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
def fixed_param_spec():
    """Workspace with a fixed parameter via measurement config."""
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
                                "name": "alpha",
                                "type": "normsys",
                                "data": {"lo": 0.9, "hi": 1.1},
                            }
                        ],
                    },
                ],
            }
        ],
        "observations": [{"name": "ch", "data": [60.0, 62.0]}],
        "measurements": [
            {
                "name": "m",
                "config": {
                    "poi": "mu",
                    "parameters": [
                        {
                            "name": "alpha",
                            "fixed": True,
                            "inits": [0.5],
                            "bounds": [[-3.0, 3.0]],
                        }
                    ],
                },
            }
        ],
        "version": "1.0.0",
    }


# -- Parameter introspection --


class TestConfigParNames:
    def test_single_channel_normfactor_only(self, normfactor_only_spec):
        model = HistFactoryModel(load_workspace(normfactor_only_spec))

        assert model.config.par_names == ["mu"]

    def test_correlated_background_has_two_parameters(
        self, correlated_background_spec
    ):
        model = HistFactoryModel(load_workspace(correlated_background_spec))

        assert model.config.par_names == [
            "correlated_bkg_uncertainty",
            "mu",
        ]

    def test_multichannel_shared_param_appears_once(
        self, multichannel_shared_normsys_spec
    ):
        """jes is shared across 3 modifiers but should appear once in par_names."""
        model = HistFactoryModel(
            load_workspace(multichannel_shared_normsys_spec)
        )

        assert model.config.par_names == ["jes", "mu"]

    def test_par_names_returns_copy(self, normfactor_only_spec):
        """Mutating returned list must not affect the config."""
        model = HistFactoryModel(load_workspace(normfactor_only_spec))

        names = model.config.par_names
        names.append("hacked")

        assert model.config.par_names == ["mu"]


class TestConfigPoiName:
    def test_poi_name_from_measurement(self, normfactor_only_spec):
        model = HistFactoryModel(load_workspace(normfactor_only_spec))

        assert model.config.poi_name == "mu"


# -- Structural introspection --


class TestConfigChannels:
    def test_single_channel(self, normfactor_only_spec):
        model = HistFactoryModel(load_workspace(normfactor_only_spec))

        assert model.config.channels == ["ch"]

    def test_multichannel_sorted_alphabetically(
        self, multichannel_shared_normsys_spec
    ):
        model = HistFactoryModel(
            load_workspace(multichannel_shared_normsys_spec)
        )

        assert model.config.channels == ["cr", "sr"]


class TestConfigSamples:
    def test_single_channel_samples(self, normfactor_only_spec):
        model = HistFactoryModel(load_workspace(normfactor_only_spec))

        assert model.config.samples == ["bkg", "sig"]

    def test_multichannel_unique_samples(
        self, multichannel_shared_normsys_spec
    ):
        """bkg appears in both channels but should be listed once."""
        model = HistFactoryModel(
            load_workspace(multichannel_shared_normsys_spec)
        )

        assert model.config.samples == ["bkg", "sig"]


class TestConfigModifiers:
    def test_correlated_background_modifiers(self, correlated_background_spec):
        model = HistFactoryModel(load_workspace(correlated_background_spec))

        assert model.config.modifiers == [
            ("correlated_bkg_uncertainty", "histosys"),
            ("mu", "normfactor"),
        ]

    def test_multichannel_shared_modifier_listed_once(
        self, multichannel_shared_normsys_spec
    ):
        model = HistFactoryModel(
            load_workspace(multichannel_shared_normsys_spec)
        )

        assert model.config.modifiers == [
            ("jes", "normsys"),
            ("mu", "normfactor"),
        ]


class TestConfigChannelNbins:
    def test_single_channel_two_bins(self, normfactor_only_spec):
        model = HistFactoryModel(load_workspace(normfactor_only_spec))

        assert model.config.channel_nbins == {"ch": 2}

    def test_multichannel_one_bin_each(
        self, multichannel_shared_normsys_spec
    ):
        model = HistFactoryModel(
            load_workspace(multichannel_shared_normsys_spec)
        )

        assert model.config.channel_nbins == {"cr": 1, "sr": 1}

    def test_nbins_total(self, multichannel_shared_normsys_spec):
        model = HistFactoryModel(
            load_workspace(multichannel_shared_normsys_spec)
        )

        assert model.config.nbins == 2


# -- Suggested defaults --


class TestConfigSuggestedInit:
    def test_normfactor_defaults_to_one(self, normfactor_only_spec):
        model = HistFactoryModel(load_workspace(normfactor_only_spec))

        assert model.config.suggested_init() == {"mu": 1.0}

    def test_correlated_background_defaults(self, correlated_background_spec):
        model = HistFactoryModel(load_workspace(correlated_background_spec))

        inits = model.config.suggested_init()
        assert inits == {
            "correlated_bkg_uncertainty": 0.0,
            "mu": 1.0,
        }

    def test_measurement_config_overrides_init(self, fixed_param_spec):
        model = HistFactoryModel(load_workspace(fixed_param_spec))

        assert model.config.suggested_init()["alpha"] == 0.5

    def test_returns_copy(self, normfactor_only_spec):
        """Mutating returned dict must not affect stored defaults."""
        model = HistFactoryModel(load_workspace(normfactor_only_spec))

        inits = model.config.suggested_init()
        inits["mu"] = 999.0

        assert model.config.suggested_init()["mu"] == 1.0


class TestConfigSuggestedBounds:
    def test_normfactor_bounds(self, normfactor_only_spec):
        model = HistFactoryModel(load_workspace(normfactor_only_spec))

        assert model.config.suggested_bounds() == {"mu": (0.0, 10.0)}

    def test_histosys_bounds(self, correlated_background_spec):
        model = HistFactoryModel(load_workspace(correlated_background_spec))

        bounds = model.config.suggested_bounds()
        assert bounds["correlated_bkg_uncertainty"] == (-5.0, 5.0)

    def test_measurement_config_overrides_bounds(self, fixed_param_spec):
        model = HistFactoryModel(load_workspace(fixed_param_spec))

        assert model.config.suggested_bounds()["alpha"] == (-3.0, 3.0)


class TestConfigSuggestedFixed:
    def test_default_parameters_are_not_fixed(self, normfactor_only_spec):
        model = HistFactoryModel(load_workspace(normfactor_only_spec))

        assert model.config.suggested_fixed() == {"mu": False}

    def test_measurement_config_can_fix_parameter(self, fixed_param_spec):
        model = HistFactoryModel(load_workspace(fixed_param_spec))

        fixed = model.config.suggested_fixed()
        assert fixed["alpha"] is True
        assert fixed["mu"] is False


# -- reset_parameters --


class TestResetParameters:
    def test_reset_restores_expected_data(self, normfactor_only_spec):
        model = HistFactoryModel(load_workspace(normfactor_only_spec))
        expected_at_init = model.expected_data()

        # Mutate mu
        model._get_param("mu").set_raw_value(jnp.array(3.0))
        assert not jnp.allclose(model.expected_data(), expected_at_init)

        # Reset
        model.reset_parameters()

        assert jnp.allclose(model.expected_data(), expected_at_init)

    def test_reset_restores_constrained_parameter(
        self, correlated_background_spec
    ):
        model = HistFactoryModel(load_workspace(correlated_background_spec))

        # Mutate nuisance parameter
        param = model._get_param("correlated_bkg_uncertainty")
        param.set_raw_value(jnp.array(2.0))

        model.reset_parameters()

        assert float(param.get_value()) == pytest.approx(0.0)


# -- __repr__ --


class TestConfigRepr:
    def test_repr_contains_model_config_header(self, normfactor_only_spec):
        model = HistFactoryModel(load_workspace(normfactor_only_spec))

        assert repr(model.config).startswith("ModelConfig")

    def test_repr_contains_channel_info(self, normfactor_only_spec):
        model = HistFactoryModel(load_workspace(normfactor_only_spec))

        text = repr(model.config)
        assert "Channels (1)" in text
        assert "ch (2 bins)" in text

    def test_repr_contains_sample_info(self, correlated_background_spec):
        model = HistFactoryModel(load_workspace(correlated_background_spec))

        text = repr(model.config)
        assert "Samples (2)" in text
        assert "background" in text
        assert "signal" in text

    def test_repr_contains_poi(self, normfactor_only_spec):
        model = HistFactoryModel(load_workspace(normfactor_only_spec))

        assert "POI: mu" in repr(model.config)

    def test_repr_contains_parameter_table_with_types(
        self, correlated_background_spec
    ):
        model = HistFactoryModel(load_workspace(correlated_background_spec))

        text = repr(model.config)
        assert "normfactor" in text
        assert "histosys" in text

    def test_repr_shows_constrained_yes_for_nuisance(
        self, correlated_background_spec
    ):
        model = HistFactoryModel(load_workspace(correlated_background_spec))

        text = repr(model.config)
        # histosys line should show "Yes" for constrained
        for line in text.split("\n"):
            if "correlated_bkg_uncertainty" in line:
                assert "Yes" in line
                break
        else:
            pytest.fail("correlated_bkg_uncertainty not found in repr")

    def test_repr_shows_constrained_no_for_normfactor(
        self, normfactor_only_spec
    ):
        model = HistFactoryModel(load_workspace(normfactor_only_spec))

        text = repr(model.config)
        for line in text.split("\n"):
            if "mu" in line and "normfactor" in line:
                assert "No" in line
                break
        else:
            pytest.fail("mu normfactor line not found in repr")

    def test_repr_singular_bin_for_single_bin_channel(
        self, multichannel_shared_normsys_spec
    ):
        model = HistFactoryModel(
            load_workspace(multichannel_shared_normsys_spec)
        )

        text = repr(model.config)
        assert "1 bin)" in text

    def test_repr_shows_fixed_yes_for_fixed_parameter(self, fixed_param_spec):
        model = HistFactoryModel(load_workspace(fixed_param_spec))

        text = repr(model.config)
        for line in text.split("\n"):
            if "alpha" in line:
                assert "Yes" in line
                break
        else:
            pytest.fail("alpha not found in repr")


# -- Identity-based hash/eq --


class TestConfigIdentity:
    def test_config_is_hashable(self, normfactor_only_spec):
        model = HistFactoryModel(load_workspace(normfactor_only_spec))

        # Must not raise
        hash(model.config)

    def test_same_config_is_equal_to_itself(self, normfactor_only_spec):
        model = HistFactoryModel(load_workspace(normfactor_only_spec))

        assert model.config == model.config

    def test_different_configs_are_not_equal(self, normfactor_only_spec):
        model_a = HistFactoryModel(load_workspace(normfactor_only_spec))
        model_b = HistFactoryModel(load_workspace(normfactor_only_spec))

        assert model_a.config != model_b.config
