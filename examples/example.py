"""Side-by-side comparison of pyhf and pyhf-jax: model building, evaluation, and fitting."""

from __future__ import annotations

import evermore as evm
import jax.numpy as jnp
import numpy as np
import optimistix as optx
import pyhf
from evermore.parameters import transform as tr
from evermore.parameters.filter import is_parameter
from evermore.util import float_array
from flax import nnx

import pyhf_jax

# ---- Shared workspace spec ----
spec = {
    "channels": [
        {
            "name": "single_channel",
            "samples": [
                {
                    "name": "signal",
                    "data": [12.0, 11.0],
                    "modifiers": [{"name": "mu", "type": "normfactor", "data": None}],
                },
                {
                    "name": "background",
                    "data": [50.0, 52.0],
                    "modifiers": [
                        {
                            "name": "correlated_bkg_uncertainty",
                            "type": "histosys",
                            "data": {
                                "hi_data": [55.0, 47.0],
                                "lo_data": [45.0, 57.0],
                            },
                        }
                    ],
                },
            ],
        }
    ],
    "observations": [{"name": "single_channel", "data": [51.0, 48.0]}],
    "measurements": [{"name": "m", "config": {"poi": "mu", "parameters": []}}],
    "version": "1.0.0",
}

# ---- Build models ----
pyhf.set_backend("numpy")
pyhf_model = pyhf.Model({"channels": spec["channels"]})
pyhf_data = np.array([51.0, 48.0] + pyhf_model.config.auxdata)
pyhf_pars = pyhf_model.config.suggested_init()

pyhfjax_ws = pyhf_jax.load_workspace(spec)
pyhfjax_model = pyhf_jax.HistFactoryModel(pyhfjax_ws)

# ---- Evaluate at init ----
pyhf_expected = pyhf_model.expected_actualdata(pyhf_pars)
pyhfjax_expected = pyhfjax_model.expected_data()

pyhf_ll = float(pyhf_model.logpdf(pyhf_pars, pyhf_data)[0])
pyhfjax_ll = float(pyhfjax_model.log_prob(pyhfjax_model.observation))

# ---- Fit: pyhf (MINUIT) ----
pyhf_bestfit_pars, _ = pyhf.infer.mle.fit(pyhf_data, pyhf_model, return_fitted_val=True)
pyhf_bestfit_expected = pyhf_model.expected_actualdata(pyhf_bestfit_pars)


# ---- Fit: pyhf-jax (optimistix BFGS) ----
def _wrap_param_jit_safe(path, param):
    if param.transform is None or (param.lower is None and param.upper is None):
        return param
    value = float_array(param.get_value())
    lower, upper = float_array(param.lower), float_array(param.upper)
    return param.replace(value=lower + (upper - lower) / 2.0 * (jnp.sin(value) + 1.0))


@nnx.jit
def pyhfjax_nll(dynamic, args):
    graphdef, static, observation = args
    m = nnx.merge(graphdef, dynamic, static)
    gd, ps, rest = nnx.split(m, is_parameter, ...)
    ps_t = nnx.map_state(_wrap_param_jit_safe, ps)
    m = nnx.merge(gd, ps_t, rest)
    return -m.log_prob(observation)


pyhfjax_unconstrained = tr.unwrap(pyhfjax_model)
pyhfjax_graphdef, pyhfjax_dynamic, pyhfjax_static = nnx.split(
    pyhfjax_unconstrained, evm.filter.is_dynamic_parameter, ...
)
pyhfjax_result = optx.minimise(
    pyhfjax_nll,
    optx.BFGS(rtol=1e-5, atol=1e-7),
    pyhfjax_dynamic,
    args=(pyhfjax_graphdef, pyhfjax_static, pyhfjax_model.observation),
    max_steps=10_000,
    throw=True,
)
pyhfjax_bestfit = tr.wrap(
    nnx.merge(pyhfjax_graphdef, pyhfjax_result.value, pyhfjax_static)
)
pyhfjax_bestfit_expected = pyhfjax_bestfit.expected_data()

# ---- Summary table ----
pyhf_bestfit_dict = dict(zip(pyhf_model.config.par_names, pyhf_bestfit_pars.tolist()))
pyhfjax_bestfit_dict = {
    n: float(pyhfjax_bestfit._get_param(n).get_value())
    for n in pyhfjax_bestfit._param_names
}

header = f"{'':30s}  {'pyhf':>20s}  {'pyhf-jax':>20s}"
sep = "-" * len(header)

print(header)
print(sep)
print(
    f"{'expected_data at init':30s}  {str(pyhf_expected.tolist()):>20s}  {str(pyhfjax_expected.tolist()):>20s}"
)
print(
    f"{'expected_data match':30s}  {str(bool(jnp.allclose(jnp.array(pyhf_expected), pyhfjax_expected))):>20s}"
)
print(f"{'log_prob at init':30s}  {pyhf_ll:>20.4f}  {pyhfjax_ll:>20.4f}")
for name in pyhfjax_bestfit._param_names:
    pyhf_val = pyhf_bestfit_dict[name]
    pyhfjax_val = pyhfjax_bestfit_dict[name]
    print(f"{'bestfit ' + name:30s}  {pyhf_val:>20.6f}  {pyhfjax_val:>20.6f}")
print(
    f"{'expected at bestfit':30s}  {str([round(x, 4) for x in pyhf_bestfit_expected.tolist()]):>20s}  {str([round(float(x), 4) for x in pyhfjax_bestfit_expected]):>20s}"
)
