# Point and interval summaries

PolarBayes provides three point estimators and five interval methods corresponding
to the [ggdist point-and-interval family](https://mjskay.github.io/ggdist/reference/point_interval.html).
Choose the point and interval independently. Defaults are `point="median"`,
`interval="qi"`, and `prob=0.95`.

## Summarize ArviZ draws directly

```python
import polarbayes as pb

summary = pb.summarize_draws(
    data,
    var_names=["mu", "theta"],
    point="mean",
    interval="hdi",
    prob=[0.5, 0.95],
)
```

`data` can be an xarray `DataTree` or `Dataset`. For a DataTree, `group="posterior"`
is the default; use `group="prior"`, for example, for prior draws. Variable
selection accepts ArviZ's `var_names` and `filter_vars`. Use
`coords={"school": ["Choate", "Deerfield"]}` to select coordinates before reduction.

Each variable is reduced over its sample dimensions before conversion to Polars.
The default dimensions come from the Dataset's `sample_dims` attribute, falling
back to ArviZ's `data.sample_dims` setting (`chain`, `draw`). Set
`sample_dims="sample"` for a single sample dimension, or pass a sequence of names.
Each variable is reduced over the sample dimensions it contains.

The result contains `variable`, remaining dimension and coordinate columns, and
the summary fields below. A variable with no `school` dimension has nulls in
`school`. Variables with unrelated dimensions are summarized independently; the
helper does not construct their Cartesian product. Unlabeled dimensions use
zero-based indices. Auxiliary coordinates that do not depend on sample dimensions
are retained.

## Summarize a Polars frame

Grouping is explicit. With `by=None`, the entire frame is one sample. Specify
every column defining a separate distribution in `by`:

```python
gathered = pb.gather_draws(data, var_names=["mu", "theta"])
summary = pb.summarize_frame(
    gathered,
    value="value",
    by=["variable", "school"],
    point="median",
    interval="qi",
    prob=[0.5, 0.95],
)
```

Grouping keys, including null keys, are preserved. `value` can also be an
expression, such as `pl.col("value").exp()`. LazyFrame input produces a LazyFrame;
the helper does not collect it.

For several spread value columns, first use `gather_variables()` with all needed
index columns, then summarize `value` grouped by `variable` and the parameter
indices. Gathering columns into one value column may promote integer draws to
floating point, which changes mode and HDI semantics as described below. Direct
summaries preserve each variable's dtype.

## Compose aggregation expressions

Use the expressions directly in `select` or `group_by().agg()`:

```python
import polars as pl

spread = pb.spread_draws(data, var_names=["theta"])
nested = spread.group_by("school").agg(
    pb.point_interval("theta", interval="hdci").alias("theta_summary")
)
flat = nested.explode("theta_summary").unnest("theta_summary")

points = spread.select(pb.point_summary("theta", method="mode").alias("mode"))
intervals = spread.select(
    pb.interval_summary("theta", method="qi", prob=[0.5, 0.95]).alias(
        "intervals"
    )
)
flat_intervals = intervals.explode("intervals").unnest("intervals")
```

`point_summary` returns a scalar Float64 aggregation. Both `interval_summary` and
`point_interval` always return `List(Struct)`, including for one probability and
one interval. Separate expressions can summarize separate value columns in the
same aggregation; give them distinct aliases.

## Statistical methods

Let \(Q\) denote the sample quantile with linear interpolation and \(p\) the
requested probability.

| Interval | Definition | Numerical implementation |
| --- | --- | --- |
| `qi` | Equal-tailed: \([Q((1-p)/2), Q((1+p)/2)]\) | Linear sample quantiles |
| `ll` | Lower one-sided: \([Q(1-p), +\infty)\) | Linear sample quantile |
| `ul` | Upper one-sided: \((-\infty, Q(p)]\) | Linear sample quantile |
| `hdi` | Highest-density region, possibly disjoint | ArviZ `hdi(method="multimodal")` |
| `hdci` | One shortest contiguous interval | ArviZ `hdi(method="nearest")` |

The supported points are `mean`, `median`, and `mode`. Mode uses ArviZ's
half-sample estimator for floating-point draws. Integer and Boolean draws use
the most frequent value, selecting the smallest value in a frequency tie.
Mode, HDI, and HDCI require NumPy-compatible dtypes: Boolean, Float32/Float64,
or signed/unsigned integers of 8–64 bits. Polars Int128 and Decimal raise
`TypeError` for these methods; cast explicitly to a supported dtype.
Floating-point storage always selects continuous estimators, even when all
observations happen to be integer-valued. Integer and Boolean HDIs use discrete
probabilities; floating-point HDIs use KDE. Mode and density intervals target
ArviZ's numerical results; they can differ from ggdist's estimators.

Continuous HDI accepts `bw="isj"` (default), `"scott"`, `"silverman"`,
`"experimental"`, or a positive numeric bandwidth. `max_modes=10` limits the
number of disjoint HDI components. These are
[ArviZ's estimator defaults](https://python.arviz.org/projects/stats/en/stable/api/generated/arviz_stats.hdi.html).
If there are too many components, ArviZ warns and retains the components with
greatest probability. These options have no effect on quantile intervals or HDCIs.
Results retain full numerical precision. At `prob=1`, `qi` and `hdci` span the
sample extrema; continuous HDI still follows ArviZ's KDE grid.

## Output and missing values

Combined summaries have these fields, in this order:

| Field | Meaning | Polars dtype |
| --- | --- | --- |
| `estimate` | Point estimate, repeated for each interval component | Float64 |
| `lower`, `upper` | Interval bounds | Float64 |
| `prob` | Requested probability | Float64 |
| `component` | Zero-based component index within each probability, ordered by lower bound | Int64 |
| `point` | Point method | String |
| `interval` | Interval method | String |

`interval_summary` returns the same interval fields without `estimate` and
`point`. Each supplied probability and disjoint component gets its own row.
Probabilities must lie in \((0, 1]\); a sequence must be nonempty. Supplied order
and repetitions are preserved. Grouping keys and retained coordinates cannot
use summary field names; direct summaries also reserve `variable`.

By default, any null or NaN makes the point and interval bounds null. With
`skipna=True`, both are removed before estimation. An empty or all-missing sample
retains one row with null estimate and bounds for each probability, including
null bounds for one-sided intervals. An empty grouped frame has no groups and
therefore no summary rows. Singletons and constants have their common value as
point estimate and as both finite density/quantile bounds.

The API supports sampled, unweighted numeric draws. Weighted estimators,
analytical distributions, arbitrary estimator callbacks, and curvewise intervals
are outside its scope.
