# pyhf-jax

JAX-native HistFactory model builder using [evermore](https://github.com/pfackeldey/evermore) primitives.

Reads pyhf workspace JSON and builds differentiable, JIT-compilable models with [Flax NNX](https://flax.readthedocs.io/).

## Install

```bash
pip install -e .
```

Requires: `jax`, `flax`, `evermore`

## Compare with pyhf

### Build models from the same workspace JSON

```python
import pyhf
import numpy as np
import pyhf_jax

spec = { ... }  # standard pyhf workspace JSON

# pyhf
pyhf_model = pyhf.Model({"channels": spec["channels"]})
pyhf_pars = pyhf_model.config.suggested_init()                 # flat list: [0.0, 1.0]
pyhf_expected = pyhf_model.expected_actualdata(pyhf_pars)       # pass pars every call
pyhf_data = np.array([51.0, 48.0] + pyhf_model.config.auxdata) # append auxiliary data
pyhf_ll = pyhf_model.logpdf(pyhf_pars, pyhf_data)

# pyhf-jax
pyhfjax_ws = pyhf_jax.load_workspace(spec)
pyhfjax_model = pyhf_jax.HistFactoryModel(pyhfjax_ws)
pyhfjax_expected = pyhfjax_model.expected_data()           # parameters live in model
pyhfjax_ll = pyhfjax_model.log_prob(pyhfjax_model.observation)  # no auxiliary data needed
```

### Config: dicts vs flat lists

```python
# pyhf: flat lists
pyhf_model.config.suggested_init()    # [0.0, 1.0]
pyhf_model.config.par_names           # ['correlated_bkg_uncertainty', 'mu']

# pyhf-jax: dicts keyed by parameter name
pyhfjax_model.config.suggested_init()    # {'correlated_bkg_uncertainty': 0.0, 'mu': 1.0}
pyhfjax_model.config.suggested_bounds()  # {'correlated_bkg_uncertainty': (-5.0, 5.0), 'mu': (0.0, 10.0)}
```

```
>>> print(pyhfjax_model.config)
ModelConfig
  Channels (1): single_channel (2 bins)
  Samples (2):  background, signal
  POI: mu

  Parameters (2):
    Name                        Type        Init  Bounds   Constrained  Fixed
    ──────────────────────────  ──────────  ────  ───────  ───────────  ─────
    correlated_bkg_uncertainty  histosys    0     (-5, 5)  Yes          No
    mu                          normfactor  1     (0, 10)  No           No
```

### Fitting

```python
# pyhf: built-in MINUIT
pyhf_bestfit_pars, pyhf_twice_nll = pyhf.infer.mle.fit(
    pyhf_data, pyhf_model, return_fitted_val=True
)

# pyhf-jax: optimistix BFGS (or any JAX optimizer)
import optimistix as optx
import evermore as evm
from evermore.parameters import transform as tr
from evermore.parameters.filter import is_parameter
from evermore.util import float_array
from flax import nnx

pyhfjax_unconstrained = tr.unwrap(pyhfjax_model)
pyhfjax_graphdef, pyhfjax_dynamic, pyhfjax_static = nnx.split(
    pyhfjax_unconstrained, evm.filter.is_dynamic_parameter, ...
)
pyhfjax_args = (pyhfjax_graphdef, pyhfjax_static, pyhfjax_model.observation)

def _wrap_param_jit_safe(path, param):
    """Apply MinuitTransform bounds in a JIT-compatible way."""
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

pyhfjax_result = optx.minimise(
    pyhfjax_nll, optx.BFGS(rtol=1e-5, atol=1e-7),
    pyhfjax_dynamic, args=pyhfjax_args, max_steps=10_000, throw=True,
)
pyhfjax_bestfit = tr.wrap(
    nnx.merge(pyhfjax_graphdef, pyhfjax_result.value, pyhfjax_static)
)
```

```
pyhf     best-fit: mu=0.000000, correlated_bkg_uncertainty=0.248554
pyhf-jax best-fit: mu=0.000000, correlated_bkg_uncertainty=0.248247
```

### Building models with api

```python
import pyhf_jax
import evermore as evm

pyhfjax_mu = evm.Parameter(value=1.0, name="mu", lower=0.0, upper=10.0)
pyhfjax_alpha = evm.NormalParameter(value=0.0, name="alpha", lower=-5.0, upper=5.0)

pyhfjax_signal = pyhf_jax.Sample("signal", nominal=[12.0, 11.0], modifiers=[
    pyhf_jax.NormFactor(pyhfjax_mu),
])
pyhfjax_background = pyhf_jax.Sample("background", nominal=[50.0, 52.0], modifiers=[
    pyhf_jax.HistoSys(pyhfjax_alpha, lo_data=[45.0, 57.0], hi_data=[55.0, 47.0]),
])
pyhfjax_channel = pyhf_jax.Channel("ch", samples=[pyhfjax_signal, pyhfjax_background])
pyhfjax_model = pyhf_jax.Model(
    channels=[pyhfjax_channel],
    observations={"ch": [60.0, 62.0]},
)

pyhfjax_model.expected_data()                # Array([62., 63.])
pyhfjax_model.log_prob(pyhfjax_model.observation)    # scalar, differentiable
```

## Supported modifiers

`normfactor`, `normsys`, `histosys`, `staterror`, `lumi`

Not yet implemented: `shapesys`, `shapefactor`

## Full example

See [`examples/example.py`](examples/example.py).
