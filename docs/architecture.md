# pyhf-jax Architecture: From pyhf to evermore

This document explains how **pyhf-jax** maps the pyhf HistFactory model structure onto
JAX-native evermore primitives. It covers the data flow, equivalent data structures,
modifier mapping, design choices, and known limitations.

---

## 1. High-Level Architecture

pyhf bundles three concerns into one library: **workspace serialization**,
**model building**, and **statistical inference** (fitting, hypothesis testing,
confidence intervals). It supports multiple backends (numpy, jax, torch) through
a backend abstraction layer.

pyhf-jax separates these concerns. It handles only the first two — parsing workspace
JSON and building a JAX-native model — and leaves inference to the downstream user.
The model is a standard Flax NNX module that exposes `expected_data()`, `log_prob()`,
and `observation`, which can be plugged into any JAX-based optimizer or sampler.

```
pyhf (monolithic)                    pyhf-jax (focused)
┌───────────────────────┐            ┌───────────────────────┐
│  Workspace JSON       │            │  workspace.py         │  ← same JSON format
│  ─────────────────    │            │  (frozen dataclasses)  │
│  Model building       │    ──►     │  parameters.py        │  ← evermore primitives
│  ─────────────────    │            │  modifiers.py         │
│  Inference            │            │  model.py             │  ← nnx.Module
│  (fit, limits, etc.)  │            └───────────────────────┘
└───────────────────────┘                    │
                                             ▼
                                    User brings their own inference
                                    (optimistix, blackjax, etc.)
```

### Why evermore?

evermore provides composable, differentiable primitives for binned likelihood
models built on top of Flax NNX. Its `Parameter`/`NormalParameter` classes are
`nnx.Variable` subclasses, so they integrate directly with JAX's JIT, autodiff,
and pytree machinery. Modifier effects (`scale`, `morphing`,
`scale_log_asymmetric`, etc.) compose via the `@` operator and apply a unified
`scale * (hist + offset)` pattern. This maps naturally to HistFactory's
multiplicative and additive modifier semantics.

---

## 2. Workspace JSON: Same Format, Different Internals

pyhf-jax reads the **same workspace JSON schema** as pyhf (version 1.0.0). The
top-level structure is:

```json
{
  "channels": [
    {
      "name": "channel_name",
      "samples": [
        {
          "name": "sample_name",
          "data": [nominal_bin_0, nominal_bin_1, ...],
          "modifiers": [
            {"name": "param_name", "type": "modifier_type", "data": ...}
          ]
        }
      ]
    }
  ],
  "observations": [
    {"name": "channel_name", "data": [obs_bin_0, obs_bin_1, ...]}
  ],
  "measurements": [
    {
      "name": "measurement_name",
      "config": {
        "poi": "parameter_of_interest_name",
        "parameters": [
          {"name": "param_name", "inits": [...], "bounds": [[lo, hi]], "fixed": false}
        ]
      }
    }
  ],
  "version": "1.0.0"
}
```

### Data structure mapping

| pyhf workspace JSON | pyhf Python | pyhf-jax Python |
|---|---|---|
| Top-level dict | `pyhf.Workspace` (dict subclass) | `WorkspaceSpec` (frozen dataclass) |
| `channels[].name` | String in `Workspace` | `ChannelSpec.name` |
| `channels[].samples[]` | Dict in `Workspace` | `SampleSpec` (frozen dataclass) |
| `channels[].samples[].data` | List of floats | `SampleSpec.nominal_data` |
| `channels[].samples[].modifiers[]` | Dict in `Workspace` | `ModifierSpec` (frozen dataclass) |
| `observations[]` | Dict in `Workspace` | `WorkspaceSpec.observations: dict[str, list[float]]` |
| `measurements[]` | Dict in `Workspace` | `MeasurementSpec` (frozen dataclass) |
| `measurements[].config.parameters[]` | Dict in `Workspace` | `ParameterConfig` (frozen dataclass) |

**Design choice: frozen dataclasses, not dicts.** pyhf's `Workspace` is a dict
subclass — mutable, untyped, validated at runtime via JSON Schema. pyhf-jax
parses the dict into frozen dataclasses at load time. This makes the spec
immutable, typed, and inspectable without runtime validation overhead. The
dataclasses carry no JAX arrays — they are pure Python data.

**Design choice: observations as a dict.** pyhf stores observations as a list of
`{"name": ..., "data": ...}` objects. pyhf-jax converts this to a
`dict[str, list[float]]` keyed by channel name for O(1) lookup when building the
observation vector.

---

## 3. Model Building: pyhf vs pyhf-jax

### pyhf's approach

pyhf uses a **Builder/Applier pattern**. For each modifier type, there is:

1. A **Builder** class that walks the workspace spec and collects modifier data
   during model construction. Builders handle the bookkeeping of which parameters
   affect which bins in which samples.

2. A **Combined Applier** class that, at evaluation time, takes the full
   parameter vector and computes the modification tensor. Appliers operate on
   stacked tensors — all modifiers of the same type are batched together.

The `Model` class orchestrates this:
- `_ModelConfig` manages parameter ordering, slicing, and metadata
- `_MainModel` handles nominal rates and modifier application
- `_ConstraintModel` builds the joint constraint PDF
- All operations go through a `tensorlib` abstraction for backend portability

pyhf's modifier application uses **interpolation codes** (code0 through code4p)
that define how modifier effects are interpolated between the nominal and
up/down variations as a function of the nuisance parameter value.

### pyhf-jax's approach

pyhf-jax replaces the Builder/Applier pattern with **evermore's composable
modifiers**. There is no separate "build" and "apply" phase — modifiers are
constructed fresh each forward pass from the current parameter values, which is
evermore's intended usage pattern.

The `HistFactoryModel` is a single `nnx.Module` that:

1. **At init**: walks the workspace spec, creates parameters via a
   `ParameterRegistry`, and stores everything as module attributes.

2. **At eval**: builds modifiers from current parameter values, composes them
   with `@`, applies them to nominals, and sums across samples per channel.

```python
# pyhf: tensor-oriented, batched
model = pyhf.Model(spec)
pars = model.config.suggested_init()
expected = model.expected_actualdata(pars)  # pars is a flat vector

# pyhf-jax: object-oriented, composable
model = pyhf_jax.HistFactoryModel(workspace_spec)
expected = model.expected_data()  # parameters live inside the model
```

---

## 4. Parameter System

### pyhf parameters

pyhf organizes parameters into **parameter sets** (`paramset` subclasses):

- `unconstrained`: free parameters (normfactor, shapefactor). No prior.
- `constrained_by_normal`: nuisance parameters with Gaussian constraint
  (normsys, histosys, staterror, lumi).
- `constrained_by_poisson`: nuisance parameters with Poisson constraint
  (shapesys).

Parameters are managed by `_ModelConfig`, which assigns each parameter set a
slice of the flat parameter vector. Parameter values are passed explicitly to
every model method (`model.logpdf(pars, data)`).

### evermore parameters

evermore has two parameter classes, both `nnx.Variable` subclasses:

- `Parameter`: unconstrained, no prior. Used for signal strength (normfactor).
- `NormalParameter`: has a `Normal(0, 1)` prior. Used for constrained nuisance
  parameters (normsys, histosys, lumi).

Parameters are **stateful** — their values live inside the object and are updated
in place. This means you don't pass a parameter vector; the model carries its own
state.

### pyhf-jax mapping

| pyhf concept | pyhf class | pyhf-jax / evermore |
|---|---|---|
| Unconstrained parameter | `unconstrained` paramset | `evm.Parameter` |
| Normal-constrained parameter | `constrained_by_normal` paramset | `evm.NormalParameter` |
| Poisson-constrained parameter | `constrained_by_poisson` paramset | Not yet implemented (stubbed) |
| Parameter init value | `paramset.suggested_init` | `Parameter(value=init)` |
| Parameter bounds | `paramset.suggested_bounds` | `Parameter(lower=lo, upper=hi)` |
| Fixed parameter | `paramset.suggested_fixed` | `Parameter(frozen=True)` |
| Parameter sharing | Same name → same `paramset` slice | Same name → same `Parameter` object |
| Flat parameter vector | `pars: list[float]` | Parameters as module attributes |
| Measurement config overrides | `_ModelConfig.set_poi()`, etc. | Applied during `ParameterRegistry.get_or_create()` |

### ParameterRegistry: sharing and deduplication

In HistFactory, a systematic uncertainty (e.g., "jet energy scale") can affect
multiple samples across multiple channels. All modifiers with the same name must
share a single parameter so that varying it affects all samples simultaneously.

pyhf handles this through its `_ModelConfig`, which maps parameter names to
slices of the flat parameter vector.

pyhf-jax uses a `ParameterRegistry` that maps parameter names to `Parameter`
objects. When `get_or_create("jes", "normsys")` is called for the second time, it
returns the same object — not a copy. Since Flax NNX tracks parameters by
identity, this ensures the shared parameter appears once in the model's state and
is optimized as a single degree of freedom.

### Defaults per modifier type

```python
_MODIFIER_DEFAULTS = {
    "normfactor": {"init": 1.0, "bounds": (0.0, 10.0), "constrained": False},
    "normsys":    {"init": 0.0, "bounds": (-5.0, 5.0), "constrained": True},
    "histosys":   {"init": 0.0, "bounds": (-5.0, 5.0), "constrained": True},
    "lumi":       {"init": 0.0, "bounds": (-5.0, 5.0), "constrained": True},
}
```

These match pyhf's defaults. Measurement config overrides (custom inits, bounds,
fixed flags) are applied on top.

---

## 5. Modifier System

### The HistFactory formula

For a single channel, the expected event rate is:

```
ν_c = Σ_s [ modifier_s(nominal_s) ]
```

where the sum runs over samples, and each sample's modifier is a composition of
all systematic effects affecting that sample.

### Modifier type mapping

| pyhf modifier | pyhf behavior | evermore equivalent | Notes |
|---|---|---|---|
| `normfactor` | Multiplicative scale factor | `param.scale()` | `Parameter(init=1.0)`, exact match at all values |
| `normsys` | Log-normal normalization uncertainty | `param.scale_log_asymmetric(up, down)` | `NormalParameter(init=0.0)`, data has `lo`/`hi` scale factors |
| `histosys` | Bin-by-bin template morphing | `param.morphing(up_template, down_template)` | `NormalParameter(init=0.0)`, data has absolute `lo_data`/`hi_data` templates |
| `staterror` | MC statistical uncertainty (Barlow-Beeston) | `StatErrors(hist=nominal, variance=uncertainties**2)` | Creates internal `NormalParameter` per bin, no external parameter |
| `lumi` | Luminosity uncertainty | `param.scale_log_symmetric(kappa)` | `NormalParameter(init=0.0)`, `kappa = 1 + relative_uncertainty` from measurement config `sigmas` |
| `shapesys` | Per-bin Poisson-constrained uncertainty | **Stubbed** (`NotImplementedError`) | Requires Poisson constraint, out of PoC scope |
| `shapefactor` | Per-bin free normalization | **Stubbed** (`NotImplementedError`) | Out of PoC scope |

### How modifiers compose

evermore modifiers produce an `OffsetAndScale` when called:

```
modifier(hist) → scale * (hist + offset)
```

Composition via `@` combines multiple modifiers:

```python
composed = normfactor_mod @ normsys_mod @ histosys_mod
result = composed(nominal)
# Internally: total_scale = product of scales, total_offset = sum of offsets
# result = total_scale * (nominal + total_offset)
```

This naturally separates **additive** effects (histosys contributes to offset)
from **multiplicative** effects (normfactor, normsys contribute to scale).

### pyhf's Builder/Applier pattern (deep dive)

pyhf uses a three-stage pipeline for modifiers: **Builder → Combined Applier →
apply()**. Understanding this pattern explains many of pyhf's design decisions
and clarifies what pyhf-jax simplifies.

**Stage 1: Builder — data collection during model construction.**

Each modifier type has a Builder class. During model construction, pyhf walks
every (channel, sample, modifier) combination in the workspace and calls
`builder.append()` for each one — even if that modifier doesn't affect that
sample (in which case it records a mask of `False`).

```python
# Simplified from pyhf's _nominal_and_modifiers_from_spec()
for channel in config.channels:
    for sample in config.samples:
        for modifier_name, modifier_type in config.modifiers:
            thismod = spec_lookup.get(channel, sample, modifier_name)  # or None
            builders[modifier_type].append(
                key=f"{modifier_type}/{modifier_name}",
                channel=channel, sample=sample,
                thismod=thismod,      # the modifier spec, or None if not applicable
                defined_samp=sample_data,
            )
```

The builder collects raw data into nested dicts. For example,
`histosys_builder` accumulates `lo_data`, `hi_data`, `nom_data`, and a boolean
`mask` per modifier-sample pair. When `finalize()` is called, it concatenates
all channel data into global-bin arrays.

**Stage 2: Combined Applier — precomputation and interpolator setup.**

After builders finalize, a Combined Applier class is instantiated per modifier
type. It receives the finalized builder data and sets up:

- A `ParamViewer` that knows how to extract this modifier's parameters from the
  flat parameter vector (using slice indices from `_ModelConfig.par_map`)
- An interpolator instance (e.g., `code4p` for histosys) preloaded with the
  lo/nom/hi histograms
- A boolean mask tensor of shape `(n_modifiers, n_samples, 1, n_global_bins)`

```python
# Simplified from histosys_combined.__init__
self.param_viewer = ParamViewer(par_shape, config.par_map, modifier_names)
self.interpolator = interpolators.code4p(histogramssets)
#                   histogramssets shape: (n_mods, n_samples, 3, n_global_bins)
#                                                            ^ lo/nom/hi
self.mask = mask_tensor  # True where modifier is active
```

**Stage 3: apply() — runtime evaluation.**

At each likelihood call, the Combined Applier's `apply(pars)` method:

1. Extracts alpha parameters: `alphas = self.param_viewer.get(pars)` (gather
   from flat vector)
2. Calls the interpolator: `deltas = self.interpolator(alphas)` (returns
   modification tensor)
3. Applies the mask: `result = where(mask, deltas, identity)` (0 for additive,
   1 for multiplicative)

The result shape is `(n_modifiers, n_samples, n_alpha_variations, n_global_bins)`.

**Final assembly: the megastack.**

`_MainModel.expected_data()` collects all modifier results and combines them
using tensor operations:

```python
deltas, factors = self._modifications(pars)
# deltas:  list of additive modification tensors  (histosys)
# factors: list of multiplicative modification tensors (normsys, normfactor, ...)

# Stack all additive mods + nominal, sum along mod axis
allsum = concatenate(deltas + [nominal_rates])
nom_plus_delta = sum(allsum, axis=0)

# Stack all multiplicative mods + (nom+delta), product along mod axis
allfac = concatenate(factors + [nom_plus_delta])
newbysample = product(allfac, axis=0)

# Sum across samples → channel event rates
expected = sum(newbysample, axis=0)
```

The formula: **`expected = (∏ factors) × (nominal + Σ deltas)`**

This "megastack" approach is vectorized and GPU-friendly — no Python loops over
modifiers or samples at evaluation time.

**Why is it complex?**

The Builder/Applier pattern handles several concerns that are genuinely hard:

- **Global binning**: All channels are concatenated into one bin axis. A
  2-channel model with 3+5 bins operates on 8-bin arrays throughout. Masks
  track which bins belong to which modifier.
- **Backend abstraction**: Operations go through `tensorlib`, so the same code
  runs on numpy, jax, torch, or tensorflow.
- **Batched evaluation**: The alpha variation axis supports evaluating the model
  at multiple parameter points simultaneously.
- **Interpolation codes**: Different modifier types use different interpolation
  algorithms (code0–code4p), configured per modifier type.

### evermore's approach: direct construction

evermore replaces all of this with a fundamentally different pattern. There are
no builders, no combined appliers, no global bin arrays, no megastack.

Instead, each parameter has methods that create modifier objects capturing the
current parameter value:

```python
# evermore: modifiers are constructed fresh each forward pass
normfactor_mod = mu_param.scale()                  # captures mu.get_value()
histosys_mod = alpha_param.morphing(up=hi, down=lo) # captures alpha.get_value()
composed = normfactor_mod @ histosys_mod            # compose via @
result = composed(nominal)                          # apply to histogram
```

Each modifier call produces an `OffsetAndScale(offset, scale)`. Composition via
`@` multiplies scales and sums offsets. Application is:
`scale * (hist + offset)`.

**Why this works for JAX**: JAX's compilation model (XLA) traces through Python
control flow at compile time and produces an optimized computation graph. The
Python loops over samples and modifiers happen during tracing, not at runtime.
So the "build modifiers in a loop" pattern compiles down to efficient fused
operations — no need for manual tensor stacking.

**What we lose**: Backend portability (JAX only), batched evaluation over
multiple alpha points (single evaluation per call), and pyhf's specific
interpolation codes.

**What we gain**: Simpler code (~70 lines for model.py's expected_data vs
pyhf's multi-hundred-line pipeline), automatic differentiation through the
entire computation, and composability with arbitrary JAX transformations (jit,
grad, vmap).

### pyhf-jax's expected_data, concretely

```python
def expected_data(self):
    channel_expectations = {}
    for meta in self._sample_metas:
        nominal = self._get_nominal(meta.nominal_key)

        # Build modifiers from current parameter values
        mods = []
        for mod_spec in meta.modifier_specs:
            param = self._get_param(mod_spec.name)
            mods.append(build_modifier(mod_spec.modifier_type, param, ...))

        # Compose and apply
        composed = mods[0] @ mods[1] @ ... @ mods[n]
        modified = composed(nominal)

        # Accumulate per channel
        channel_expectations[ch] += modified

    return concatenate(channel_expectations, sorted by channel name)
```

The loop over samples and modifiers is Python-level. JAX traces through it once
and compiles the entire computation into a single XLA program. Subsequent calls
execute the compiled version directly.

### build_modifier dispatch

`modifiers.py` contains a single `build_modifier()` function that dispatches on
the modifier type string. It is intentionally simple — a series of if/elif
branches that call the appropriate evermore method. No class hierarchy, no
registration system, no metaprogramming.

```python
def build_modifier(modifier_type, param, data, nominal, *, lumi_kappa=None):
    if modifier_type == "normfactor":
        return param.scale()
    if modifier_type == "histosys":
        return param.morphing(up_template=jnp.array(data["hi_data"]),
                              down_template=jnp.array(data["lo_data"]))
    # ... etc
```

### Side-by-side summary

| Aspect | pyhf | pyhf-jax / evermore |
|---|---|---|
| Modifier data collection | Builder classes walk spec, accumulate data | Workspace dataclasses store data; model reads at eval time |
| Modifier precomputation | Combined Applier sets up interpolators, masks, ParamViewers | None — modifiers constructed fresh each call |
| Parameter extraction | `ParamViewer.get(pars)` gathers from flat vector | `param.get_value()` reads from nnx.Variable |
| Interpolation | Configurable code0–code4p | evermore's built-in effects (different math) |
| Additive/multiplicative split | Explicit `op_code` + separate tensor stacks | Implicit in `OffsetAndScale` composition |
| Final assembly | Megastack: `product(factors) × sum(deltas + nominal)` | `@` composition: `total_scale * (hist + total_offset)` |
| Global binning | All channels concatenated into one bin axis | Per-sample arrays, concatenated at the end |
| Backend | numpy, jax, torch, tensorflow via tensorlib | JAX only |
| Differentiation | Backend-dependent (jax backend supports grad) | Native JAX autodiff |
| Code size (expected_data) | ~200 lines across pdf.py + modifier classes | ~40 lines in model.py |

---

## 6. The Model: HistFactoryModel (nnx.Module)

### Flax NNX constraints

Flax NNX modules are pytrees. This means:

- **JAX arrays** must be stored as `nnx.Variable` subclasses (e.g., `nnx.Param`,
  `nnx.data`, or evermore's `Parameter`/`NormalParameter`).
- **Static metadata** (Python strings, ints, frozen dataclasses) can be stored as
  plain attributes — NNX treats them as static during `jit`.
- **No mixing** — you cannot put JAX arrays inside a plain dict or list attribute
  and expect NNX to trace through them.

### Storage design

This led to a key design decision: separate static metadata from JAX data.

```python
@dataclass(frozen=True)
class _SampleMeta:
    """Static metadata — no JAX arrays."""
    channel_name: str
    sample_name: str
    nominal_key: str              # key for looking up the nominal array
    modifier_specs: tuple[ModifierSpec, ...]  # frozen, no JAX data

class HistFactoryModel(nnx.Module):
    # Static metadata (Python objects, not JAX-traced)
    _sample_metas: tuple[_SampleMeta, ...]
    _channel_names: list[str]
    _param_names: list[str]
    _nominal_keys: list[str]
    _staterror_keys: list[str]

    # JAX data stored as individual attributes (NNX-tracked)
    # _nom_{sanitized_key}: nnx.data(jnp.array)     — nominal histograms
    # _p_{sanitized_name}:  evm.Parameter            — model parameters
    # _se_{sanitized_key}:  StatErrors               — staterror modules
    # _observation:         nnx.data(jnp.array)      — observed data
```

**Why individual attributes instead of a dict?** Flax NNX tracks `nnx.Variable`
subclasses by discovering them as attributes on `nnx.Module` instances. A plain
dict of arrays would not be tracked. Individual attributes with deterministic
names (e.g., `_nom_single_channel__background`) ensure NNX discovers and tracks
everything.

**Why `_SampleMeta`?** The model needs to know which modifiers to build for
which sample, what nominal to use, and which channel the sample belongs to. This
metadata must survive `jit` tracing, which means it must be static. Frozen
dataclasses are hashable and treated as static by JAX.

### Attribute naming: `_sanitize_attr_name`

pyhf parameter names can contain characters invalid in Python identifiers (e.g.,
`correlated_bkg_uncertainty` is fine, but a name with dots or spaces would not
be). The `_sanitize_attr_name` function replaces non-alphanumeric characters with
underscores, producing valid attribute names.

### expected_data()

```
For each _SampleMeta (deterministic order):
  1. Look up nominal array via _get_nominal(meta.nominal_key)
  2. For each modifier spec:
     - Skip stubbed types
     - For staterror: look up stored StatErrors instance
     - For others: look up parameter, call build_modifier()
  3. Compose modifiers: mod1 @ mod2 @ ... @ modN
  4. Apply to nominal: modified = composed(nominal)
  5. Accumulate into channel dict: channel_expectations[ch] += modified

Concatenate channel expectations in sorted order → flat array
```

### log_prob(observed)

```python
def log_prob(self, observed):
    expected = self.expected_data()
    main_ll = evm.pdf.PoissonContinuous(expected).log_prob(observed).sum()
    constraint_ll = evm.util.sum_over_leaves(evm.loss.get_log_probs(self))
    return main_ll + constraint_ll
```

- **Main term**: Poisson likelihood across all bins.
- **Constraint term**: `get_log_probs(self)` automatically finds all
  `NormalParameter` instances in the module tree and evaluates their
  `Normal(0, 1)` prior log-probabilities.

This mirrors pyhf's likelihood structure:

```
log L(μ, θ) = Σ_cb log Pois(n_cb | ν_cb(μ, θ)) + Σ_j log π_j(a_j | θ_j)
```

where the first sum is the main Poisson term and the second is the constraint
(auxiliary measurement) term.

### Channel ordering

Both pyhf and pyhf-jax sort channels **alphabetically by name**. This determines
the order of bins in the flat `expected_data()` and `observation` arrays. Within
each channel, samples are also sorted alphabetically.

---

## 7. Constraint Terms: pyhf vs evermore

### pyhf's approach

pyhf builds a `_ConstraintModel` that constructs a joint PDF over auxiliary data:

- For `constrained_by_normal` parameters: a multivariate Gaussian constraint
  `Normal(auxdata | θ)` where `auxdata` comes from the workspace (typically 0.0
  for unit-normal parameterizations).
- For `constrained_by_poisson` parameters: a Poisson constraint with rate
  factors.

The auxiliary data is appended to the observation vector, so `data = [obs | aux]`
and the full likelihood includes both Poisson(obs) and Normal/Poisson(aux) terms.

### evermore's approach

evermore takes a simpler path: `NormalParameter` has a built-in `Normal(0, 1)`
prior. The `get_log_probs(model)` function walks the module tree, finds all
parameters with priors, and evaluates `prior.log_prob(param_value)`.

There is no explicit auxiliary data vector. The constraint is implicit — a
`NormalParameter` at value 0.0 has `log_prob = 0.0` (peak of the unit normal),
and deviations from 0.0 are penalized.

### Consequence: unnormalized log-probabilities

evermore's `Normal.log_prob` is **unnormalized** — it returns `0.0` at the peak,
not `-0.5 * log(2π)`. This means the absolute NLL value from pyhf-jax differs
from pyhf by a constant offset (the sum of normalization constants across all
constrained parameters and Poisson bins).

This does **not** affect:
- Optimization (the minimum is at the same parameter values)
- Likelihood ratios (the constant cancels)
- Gradients (derivative of a constant is zero)

It does affect:
- Direct comparison of NLL values between pyhf and pyhf-jax
- Goodness-of-fit p-values based on absolute NLL (not implemented here anyway)

---

## 8. Interpolation: A Known Difference

### pyhf interpolation codes

pyhf uses polynomial + exponential interpolation (code4/code4p by default) for
`normsys` and `histosys`. These ensure smooth, well-behaved interpolation with
continuous derivatives, especially at large parameter values.

### evermore interpolation

evermore uses its own interpolation functions:

- `AsymmetricExponential` for `scale_log_asymmetric` (normsys equivalent)
- `VerticalTemplateMorphing` for `morphing` (histosys equivalent)

These are different mathematical functions from pyhf's code4/code4p.

### Impact

**At parameter init values (all nuisance parameters at 0):** both produce
identity — `expected_data` matches exactly. This is guaranteed by construction
(all interpolation codes agree at the ±0σ point).

**At non-zero parameter values:** the interpolated effects differ. This means:
- Best-fit parameter values will differ slightly between pyhf and pyhf-jax
- Expected data at best-fit will differ slightly
- The difference is small for parameters near their init values

For `normfactor` (which uses a linear scale effect), the match is **exact at all
parameter values** since there is no interpolation involved.

---

## 9. Optimization: The unwrap/wrap Pattern

pyhf-jax does not include a built-in fitting routine. The quickstart example
demonstrates how to fit using [optimistix](https://github.com/patrick-kidger/optimistix)
(a JAX-native optimizer).

### The problem

Unbounded optimizers like BFGS can push parameters outside their valid domain
(e.g., a normfactor going negative). pyhf handles this internally with bounded
optimization (MINUIT). pyhf-jax needs a way to enforce bounds with an unbounded
optimizer.

### The solution: MinuitTransform

evermore provides a `MinuitTransform` that maps between constrained and
unconstrained spaces using the MINUIT arcsin/sin bijection:

```
unconstrained (internal) ←→ constrained (external)

unwrap: x_internal = arcsin(2 * (x - lower) / (upper - lower) - 1)
wrap:   x_external = lower + (upper - lower) / 2 * (sin(x_internal) + 1)
```

The optimizer operates in unconstrained space (can go to ±∞), and the sin
transform maps back to the bounded domain.

### The JIT complication

evermore's `tr.wrap()` uses `jax.experimental.checkify` for runtime assertion
checks (finite bounds, in-bounds values). These assertions cannot be traced
through `jax.jit`, so `tr.wrap()` fails inside JIT-compiled functions.

The workaround in the quickstart is a JIT-safe version that applies the same
math without the assertions:

```python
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
```

The full optimization workflow:

```python
# 1. Move to unconstrained space (outside JIT — checkify OK)
model_unconstrained = tr.unwrap(model)

# 2. Split into optimizable (dynamic) and fixed (static) parts
graphdef, dynamic, static = nnx.split(
    model_unconstrained, evm.filter.is_dynamic_parameter, ...
)

# 3. Loss function: merge, wrap (JIT-safe), evaluate
@nnx.jit
def nll(dynamic, args):
    graphdef, static, observation = args
    m = nnx.merge(graphdef, dynamic, static)
    gd, ps, rest = nnx.split(m, is_parameter, ...)
    ps_t = nnx.map_state(_wrap_param_jit_safe, ps)
    m = nnx.merge(gd, ps_t, rest)
    return -m.log_prob(observation)

# 4. Optimize
result = optx.minimise(nll, solver, dynamic, args=args, ...)

# 5. Wrap back to constrained space (outside JIT — checkify OK)
bestfit_model = tr.wrap(nnx.merge(graphdef, result.value, static))
```

---

## 10. Flax NNX Integration: split/merge

Flax NNX's `split`/`merge` is how JAX transformations (jit, grad, vmap) work
with stateful modules. This replaces pyhf's approach of passing a flat parameter
vector to every function.

```python
# pyhf: functional — parameters passed explicitly
pars = model.config.suggested_init()
model.logpdf(pars, data)

# pyhf-jax / Flax NNX: stateful — parameters live in the module
model.log_prob(observation)

# For JIT/grad, split the module into structure + state:
graphdef, dynamic, static = nnx.split(model, evm.filter.is_dynamic_parameter, ...)
# graphdef: module structure (class hierarchy, attribute names)
# dynamic:  parameter values (what you optimize / differentiate)
# static:   everything else (nominals, observations, metadata)

# Reconstruct inside JIT:
model_restored = nnx.merge(graphdef, dynamic, static)
```

The `evm.filter.is_dynamic_parameter` filter selects only unfrozen `Parameter`
and `NormalParameter` instances, excluding frozen parameters and non-parameter
data.

---

## 11. Model Configuration: `model.config`

pyhf provides a rich `model.config` API (`_ModelConfig`) that lets users inspect
parameters, query defaults, and understand model structure interactively. This is
one of pyhf's best UX features — you can explore a model without reading its
source.

pyhf-jax provides an equivalent via `ModelConfig`, accessible as `model.config`.

### pyhf vs pyhf-jax config comparison

| pyhf `model.config` | pyhf-jax `model.config` | Notes |
|---|---|---|
| `par_names` → `['mu', 'alpha[0]', 'alpha[1]']` | `par_names` → `['alpha', 'mu']` | pyhf expands vector params with bin indices; pyhf-jax lists parameter names |
| `par_order` → `['mu', 'alpha']` | `par_names` (same) | No separate order vs expanded names |
| `poi_name` → `'mu'` | `poi_name` → `'mu'` | Same |
| `suggested_init()` → `[1.0, 0.0, 0.0]` | `suggested_init()` → `{'mu': 1.0, 'alpha': 0.0}` | **Dict, not list** — unambiguous |
| `suggested_bounds()` → `[(0,10), (-5,5), (-5,5)]` | `suggested_bounds()` → `{'mu': (0.0, 10.0), ...}` | **Dict, not list** |
| `suggested_fixed()` → `[False, False, False]` | `suggested_fixed()` → `{'mu': False, ...}` | **Dict, not list** |
| `par_slice('alpha')` → `slice(1, 3)` | N/A | No flat parameter vector |
| `param_set('alpha')` → paramset object | N/A | Parameters accessed via `model._get_param()` |
| `channels` → `['ch']` | `channels` → `['ch']` | Same |
| `samples` → `['bkg', 'sig']` | `samples` → `['bkg', 'sig']` | Same |
| `modifiers` → `[('mu', 'normfactor'), ...]` | `modifiers` → `[('mu', 'normfactor'), ...]` | Same |
| `channel_nbins` → `{'ch': 2}` | `channel_nbins` → `{'ch': 2}` | Same |
| `auxdata` → `[0.0]` | N/A | Constraints implicit in evermore |
| N/A | `nbins` → `2` | Total bins shorthand |
| N/A | `reset_parameters()` (on model) | Resets all params to suggested_init |

### Key design decision: dicts over flat lists

pyhf returns flat lists ordered by `par_order`. With a 50-parameter model,
`suggested_init()` returns a list of 50 floats with no indication of which is
which. You need `par_slice()` or `par_names` to decode it.

pyhf-jax uses `dict[str, ...]` keyed by parameter name. The result is
self-documenting:

```python
# pyhf: which float is which?
model.config.suggested_init()  # [1.0, 0.0, 0.0, 0.0, 0.0]

# pyhf-jax: clear from the keys
model.config.suggested_init()  # {'mu': 1.0, 'jes': 0.0, 'alpha': 0.0}
```

### `__repr__` for interactive exploration

`ModelConfig` has a formatted `__repr__` that prints a summary table:

```
ModelConfig
  Channels (2): cr (1 bin), sr (1 bin)
  Samples (2):  bkg, sig
  POI: mu

  Parameters (2):
    Name  Type        Init  Bounds   Constrained  Fixed
    ────  ──────────  ────  ───────  ───────────  ─────
    jes   normsys     0     (-5, 5)  Yes          No
    mu    normfactor  1     (0, 10)  No           No
```

### `reset_parameters()`

After fitting, users can reset the model to its initial state:

```python
model.reset_parameters()  # all params back to suggested_init values
```

This mutates the parameter values in place using the defaults stored at
construction time. The config itself is immutable — it preserves the original
defaults regardless of what happens to the parameters.

### NNX/JIT safety

`ModelConfig` uses identity-based `__hash__` and `__eq__` (`hash(self) = id(self)`,
`self == other` iff `self is other`). This ensures it works as a static attribute
on an `nnx.Module` without breaking JIT tracing or recompilation logic.

---

## 12. Summary of Design Choices

| Decision | Choice | Rationale |
|---|---|---|
| Workspace representation | Frozen dataclasses | Immutable, typed, no JAX dependency |
| Parameter storage | Individual `nnx.Module` attributes | Required by Flax NNX for tracking |
| Parameter sharing | Registry with identity-based dedup | Shared systematics → same object |
| Modifier construction | Fresh each forward pass | evermore's intended pattern; captures current param values |
| Modifier composition | `@` operator | Clean, readable, handled by evermore |
| Static metadata | `_SampleMeta` frozen dataclass | Survives JIT tracing; no JAX arrays |
| Nominal storage | `nnx.data()` per sample | NNX-tracked, avoids dict-of-arrays issues |
| Constraint terms | `get_log_probs(self)` auto-discovery | evermore walks the module tree; no manual bookkeeping |
| Channel ordering | Alphabetical | Matches pyhf convention |
| Bounds enforcement | MinuitTransform (arcsin/sin) | Standard HEP approach (MINUIT) |
| Inference | Not included | Separation of concerns; user's choice |
| shapesys/shapefactor | Stubbed with NotImplementedError | Out of PoC scope |
| Config defaults format | `dict[str, ...]` keyed by name | Self-documenting; no need for par_slice to decode |
| Config identity hash | `hash = id(self)` | NNX/JIT safe as static attribute |
| Parameter reset | `model.reset_parameters()` | Uses stored defaults from config |

---

## 13. Module Responsibilities

```
workspace.py     Pure data extraction. No JAX. Frozen dataclasses.
                 load_workspace() → WorkspaceSpec

parameters.py    Parameter creation and deduplication.
                 ParameterRegistry maps (name, type) → Parameter object.

modifiers.py     Modifier dispatch. Maps pyhf type string → evermore call.
                 build_modifier() → ModifierBase

model.py         The model. nnx.Module with expected_data(), log_prob(),
                 observation, config, reset_parameters(). Orchestrates
                 everything above.

config.py        Model configuration and introspection. ModelConfig with
                 par_names, channels, suggested_init(), __repr__, etc.
```

---

## 14. Test Strategy and Cross-Validation

The test suite validates pyhf-jax against pyhf at multiple levels:

1. **Unit tests per module**: workspace parsing, parameter creation, modifier
   behavior at init and under parameter variation.

2. **Integration tests**: full model `expected_data()` and `log_prob()` for
   various workspace configurations (normfactor-only, histosys + normfactor,
   multi-channel with shared normsys, staterror).

3. **Cross-validation with pyhf**: for each test workspace, build the equivalent
   pyhf model, compare `expected_data` at init. Must match within `rtol=1e-6`.

4. **JAX compatibility**: `nnx.jit(model.expected_data)()` and
   `nnx.jit(model.log_prob)(model, obs)` must work without error.

The cross-validation is limited to **init values** (all parameters at defaults)
because of the interpolation difference described in section 8. At init, all
interpolation codes agree, so the match is exact.
