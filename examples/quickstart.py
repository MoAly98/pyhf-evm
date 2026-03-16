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

# ---- Build model from pyhf workspace spec ----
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

ws = pyhf_jax.load_workspace(spec)
model = pyhf_jax.HistFactoryModel(ws)

# ---- Expected event rates ----
print("Expected data:", model.expected_data())
print("Observation:  ", model.observation)

# ---- Log-likelihood ----
ll = model.log_prob(model.observation)
print(f"Log-likelihood: {ll:.6f}")

# ---- JIT compilation ----
jitted_ll = nnx.jit(pyhf_jax.HistFactoryModel.log_prob)
ll_jit = jitted_ll(model, model.observation)
print(f"JIT log-likelihood: {ll_jit:.6f}")

# ---- Fit with optimistix (BFGS) ----
print("\n--- Fitting with optimistix (BFGS) ---")

# Move parameters to unconstrained space to enforce bounds during optimization
model_unconstrained = tr.unwrap(model)


def _wrap_param_jit_safe(path, param):
    """MinuitTransform wrap math without checkify assertions (JIT-safe)."""
    if param.transform is None:
        return param
    if param.lower is None and param.upper is None:
        return param
    value = float_array(param.get_value())
    lower = float_array(param.lower)
    upper = float_array(param.upper)
    new_value = lower + (upper - lower) / 2.0 * (jnp.sin(value) + 1.0)
    return param.replace(value=new_value)


@nnx.jit
def nll(dynamic, args):
    graphdef, static, observation = args
    m = nnx.merge(graphdef, dynamic, static)
    # Transform from unconstrained → constrained space (JIT-safe, no checkify)
    gd, ps, rest = nnx.split(m, is_parameter, ...)
    ps_t = nnx.map_state(_wrap_param_jit_safe, ps)
    m = nnx.merge(gd, ps_t, rest)
    return -m.log_prob(observation)


graphdef, dynamic, static = nnx.split(
    model_unconstrained, evm.filter.is_dynamic_parameter, ...
)
args = (graphdef, static, model.observation)

solver = optx.BFGS(rtol=1e-5, atol=1e-7)
result = optx.minimise(
    nll,
    solver,
    dynamic,
    args=args,
    max_steps=10_000,
    throw=True,
)

# Wrap best-fit back to constrained space
bestfit_model = tr.wrap(nnx.merge(graphdef, result.value, static))

print("Best-fit parameters:")
for name in bestfit_model._param_names:
    param = bestfit_model._get_param(name)
    print(f"  {name} = {float(param.get_value()):.6f}")
print(f"Best-fit expected data: {bestfit_model.expected_data()}")

# ---- Cross-check with pyhf ----
print("\n--- Cross-check with pyhf ---")
pyhf.set_backend("numpy")

pyhf_model = pyhf.simplemodels.correlated_background(
    signal=[12.0, 11.0],
    bkg=[50.0, 52.0],
    bkg_up=[55.0, 47.0],
    bkg_down=[45.0, 57.0],
)
data = np.array([51.0, 48.0] + pyhf_model.config.auxdata)
bestfit_pars, twice_nll = pyhf.infer.mle.fit(data, pyhf_model, return_fitted_val=True)

print("pyhf best-fit parameters:")
for name, val in zip(pyhf_model.config.par_names, bestfit_pars.tolist()):
    print(f"  {name} = {val:.6f}")
print(
    f"pyhf best-fit expected data: "
    f"{pyhf_model.expected_actualdata(bestfit_pars).tolist()}"
)

# expected_data at init should match exactly
pyhf_expected = pyhf_model.expected_actualdata(pyhf_model.config.suggested_init())
our_expected = model.expected_data()
print(
    f"\nexpected_data at init match: "
    f"{bool(jnp.allclose(jnp.array(pyhf_expected), our_expected))}"
)
