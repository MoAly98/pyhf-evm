from __future__ import annotations

import jax.numpy as jnp
import pytest

import evermore as evm

from pyhf_jax.modifiers import STUBBED_MODIFIERS, build_modifier


class TestNormfactorModifier:
    def test_identity_at_init(self):
        param = evm.Parameter(value=1.0, name="mu")
        mod = build_modifier("normfactor", param, data=None, nominal=jnp.array([50.0, 52.0]))
        result = mod(jnp.array([50.0, 52.0]))
        assert result == pytest.approx([50.0, 52.0])

    def test_scales_by_parameter_value(self):
        param = evm.Parameter(value=2.0, name="mu")
        mod = build_modifier("normfactor", param, data=None, nominal=jnp.array([50.0, 52.0]))
        result = mod(jnp.array([50.0, 52.0]))
        assert result == pytest.approx([100.0, 104.0])

    def test_zero_parameter_zeroes_histogram(self):
        param = evm.Parameter(value=0.0, name="mu")
        mod = build_modifier("normfactor", param, data=None, nominal=jnp.array([50.0, 52.0]))
        result = mod(jnp.array([50.0, 52.0]))
        assert result == pytest.approx([0.0, 0.0])


class TestNormsysModifier:
    def test_identity_at_init(self):
        param = evm.NormalParameter(value=0.0, name="syst")
        data = {"lo": 0.9, "hi": 1.1}
        mod = build_modifier("normsys", param, data=data, nominal=jnp.array([100.0]))
        result = mod(jnp.array([100.0]))
        assert result == pytest.approx([100.0])

    def test_positive_shift_scales_up(self):
        param = evm.NormalParameter(value=1.0, name="syst")
        data = {"lo": 0.9, "hi": 1.1}
        mod = build_modifier("normsys", param, data=data, nominal=jnp.array([100.0]))
        result = mod(jnp.array([100.0]))
        # At +1 sigma, scale should be approximately 1.1
        assert float(result[0]) > 100.0


class TestHistosysModifier:
    def test_identity_at_init(self):
        param = evm.NormalParameter(value=0.0, name="syst")
        data = {"lo_data": [45.0, 57.0], "hi_data": [55.0, 47.0]}
        nominal = jnp.array([50.0, 52.0])
        mod = build_modifier("histosys", param, data=data, nominal=nominal)
        result = mod(nominal)
        assert result == pytest.approx([50.0, 52.0])

    def test_positive_shift_morphs_toward_hi(self):
        param = evm.NormalParameter(value=1.0, name="syst")
        data = {"lo_data": [40.0], "hi_data": [60.0]}
        nominal = jnp.array([50.0])
        mod = build_modifier("histosys", param, data=data, nominal=nominal)
        result = mod(nominal)
        # At +1 sigma, should morph toward hi_data [60.0]
        assert float(result[0]) == pytest.approx(60.0)

    def test_negative_shift_morphs_toward_lo(self):
        param = evm.NormalParameter(value=-1.0, name="syst")
        data = {"lo_data": [40.0], "hi_data": [60.0]}
        nominal = jnp.array([50.0])
        mod = build_modifier("histosys", param, data=data, nominal=nominal)
        result = mod(nominal)
        # At -1 sigma, should morph toward lo_data [40.0]
        assert float(result[0]) == pytest.approx(40.0)


class TestStaterrorModifier:
    def test_identity_at_init(self):
        nominal = jnp.array([50.0, 52.0])
        uncertainties = [7.0, 10.0]
        mod = build_modifier("staterror", None, data=uncertainties, nominal=nominal)
        result = mod(nominal)
        assert result == pytest.approx([50.0, 52.0], rel=1e-5)


class TestLumiModifier:
    def test_identity_at_init(self):
        param = evm.NormalParameter(value=0.0, name="lumi")
        nominal = jnp.array([100.0])
        mod = build_modifier("lumi", param, data=None, nominal=nominal, lumi_kappa=1.05)
        result = mod(nominal)
        # At theta=0, kappa^0 = 1.0, so no change
        assert result == pytest.approx([100.0])

    def test_positive_shift_scales_up(self):
        param = evm.NormalParameter(value=1.0, name="lumi")
        nominal = jnp.array([100.0])
        mod = build_modifier("lumi", param, data=None, nominal=nominal, lumi_kappa=1.05)
        result = mod(nominal)
        # At theta=1, scale = 1.05^1 = 1.05
        assert float(result[0]) == pytest.approx(105.0)


class TestStubbedModifiers:
    @pytest.mark.parametrize("mod_type", sorted(STUBBED_MODIFIERS))
    def test_raises_not_implemented(self, mod_type):
        with pytest.raises(NotImplementedError, match=mod_type):
            build_modifier(mod_type, None, data=None, nominal=jnp.array([1.0]))
