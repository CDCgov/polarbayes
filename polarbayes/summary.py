"""Composable point estimates and probability intervals for sampled draws."""

from collections.abc import Mapping, Sequence
from math import prod
from numbers import Integral, Real

import arviz_base as az
import numpy as np
import polars as pl
import xarray as xr
from arviz_stats.base import array_stats

_POINTS = ("mean", "median", "mode")
_INTERVALS = ("qi", "ll", "ul", "hdi", "hdci")
_INTERVAL_SCHEMA = {
    "lower": pl.Float64,
    "upper": pl.Float64,
    "prob": pl.Float64,
    "component": pl.Int64,
    "interval": pl.String,
}
_SUMMARY_SCHEMA = {
    "estimate": pl.Float64,
    "lower": pl.Float64,
    "upper": pl.Float64,
    "prob": pl.Float64,
    "component": pl.Int64,
    "point": pl.String,
    "interval": pl.String,
}
_INTERVAL_DTYPE = pl.List(pl.Struct(_INTERVAL_SCHEMA))
_SUMMARY_DTYPE = pl.List(pl.Struct(_SUMMARY_SCHEMA))


def _validate_method(method, choices, argument):
    if method not in choices:
        raise ValueError(
            f"{argument} must be one of {choices}; got {method!r}"
        )


def _probabilities(prob):
    if isinstance(prob, np.ndarray) and prob.ndim == 0:
        prob = prob.item()
    if isinstance(prob, Real):
        prob = [prob]
    elif isinstance(prob, (str, bytes)) or not isinstance(
        prob, (Sequence, np.ndarray)
    ):
        raise ValueError(  # noqa: TRY004
            "prob must be a probability or a nonempty sequence"
        )
    if not len(prob) or any(
        not isinstance(p, Real)
        or isinstance(p, (bool, np.bool_))
        or not 0 < p <= 1
        for p in prob
    ):
        raise ValueError("prob must contain probabilities in (0, 1]")
    return tuple(float(p) for p in prob)


def _validate_options(method, prob, bw, max_modes):
    _validate_method(method, _INTERVALS, "interval method")
    probs = _probabilities(prob)
    if (
        isinstance(max_modes, (bool, np.bool_))
        or not isinstance(max_modes, Integral)
        or max_modes < 1
    ):
        raise ValueError("max_modes must be a positive integer")
    if not (
        isinstance(bw, str)
        and bw in ("isj", "scott", "silverman", "experimental")
        or isinstance(bw, Real)
        and not isinstance(bw, (bool, np.bool_))
        and np.isfinite(bw)
        and bw > 0
    ):
        raise ValueError(
            "bw must be a positive bandwidth or an ArviZ bandwidth rule"
        )
    return probs


def _value_expr(value):
    if isinstance(value, str):
        return pl.col(value)
    if isinstance(value, pl.Expr):
        return value
    raise TypeError("value must be a column name or a Polars expression")


def _native_sample(value, skipna):
    # Addition rejects strings and temporal values while admitting Boolean draws.
    numeric = (value + pl.lit(0.0)).cast(pl.Float64)
    clean = numeric.filter(numeric.is_not_null() & ~numeric.is_nan())
    valid = clean.len() > 0
    if not skipna:
        valid = valid & (clean.len() == value.len())
    return clean, valid


def _sample_array(values, skipna):
    """Remove missing values without promoting integer/Boolean draws to float."""
    if isinstance(values, pl.Series):
        if not (
            (values.dtype.is_integer() and values.dtype != pl.Int128)
            or values.dtype.is_float()
            or values.dtype in (pl.Boolean, pl.Null)
        ):
            raise TypeError(
                "summary values must use a NumPy-compatible integer, float, "
                f"or Boolean dtype; got {values.dtype}"
            )
        if not skipna and values.null_count():
            return None
        values = values.drop_nulls().to_numpy()
    values = np.asarray(values).ravel()
    if values.dtype.kind not in "biuf":
        raise TypeError("summary values must be numeric or Boolean")
    missing = np.isnan(values)
    if not skipna and missing.any():
        return None
    values = values[~missing]
    return values if values.size else None


def _mode(values):
    if values is None:
        return None
    if values.size == 1 or np.all(values == values[0]):
        return float(values[0])
    return float(array_stats.mode(values, round_to=None))


def point_summary(
    value: str | pl.Expr, *, method: str = "median", skipna: bool = False
) -> pl.Expr:
    """Build a scalar Float64 Polars aggregation expression.

    Parameters
    ----------
    value
        Column name or expression yielding numeric or Boolean draws.
    method
        One of ``"mean"``, ``"median"`` (default), or ``"mode"``.
        Mode uses ArviZ's half-sample estimator for floating-point draws
        and the most frequent value for integer/Boolean draws. Discrete
        frequency ties select the smallest value. Mode requires a
        NumPy-compatible dtype; Polars Int128 and Decimal are rejected.
    skipna
        Remove both nulls and NaNs if true. Otherwise any missing draw
        gives a null estimate. Empty samples always give null.

    Returns
    -------
    pl.Expr
        Scalar aggregation, usable in ``select`` or ``group_by().agg()``.
    """
    _validate_method(method, _POINTS, "point method")
    value = _value_expr(value)
    if method == "mode":
        return value.map_batches(
            lambda s: _mode(_sample_array(s, skipna)),
            return_dtype=pl.Float64,
            returns_scalar=True,
        )
    clean, valid = _native_sample(value, skipna)
    estimate = clean.mean() if method == "mean" else clean.median()
    return pl.when(valid).then(estimate).otherwise(None).cast(pl.Float64)


def _density_bounds(values, method, prob, bw, max_modes):
    if values is None:
        return [(None, None)]
    if values.size == 1 or np.all(values == values[0]):
        return [(float(values[0]), float(values[0]))]
    kwargs = {"bw": bw} if method == "hdi" and values.dtype.kind == "f" else {}
    bounds = array_stats.hdi(
        values,
        prob=prob,
        method="multimodal" if method == "hdi" else "nearest",
        max_modes=max_modes,
        **kwargs,
    )
    bounds = np.asarray(bounds).reshape(-1, 2)
    bounds = bounds[~np.isnan(bounds).any(axis=1)]
    return sorted((float(lo), float(hi)) for lo, hi in bounds) or [
        (None, None)
    ]


def _interval_rows(values, method, probs, bw, max_modes):
    rows = []
    quantile_values = (
        values.astype(np.float64)
        if values is not None and method in ("qi", "ll", "ul")
        else values
    )
    for prob in probs:
        if method in ("hdi", "hdci"):
            bounds = _density_bounds(values, method, prob, bw, max_modes)
        elif values is None:
            bounds = [(None, None)]
        elif method == "qi":
            bounds = [
                np.quantile(quantile_values, [(1 - prob) / 2, (1 + prob) / 2])
            ]
        elif method == "ll":
            bounds = [(np.quantile(quantile_values, 1 - prob), np.inf)]
        else:
            bounds = [(-np.inf, np.quantile(quantile_values, prob))]
        rows.extend(
            {
                "lower": lo,
                "upper": hi,
                "prob": prob,
                "component": component,
                "interval": method,
            }
            for component, (lo, hi) in enumerate(bounds)
        )
    return rows


def _native_intervals(value, method, probs, skipna, estimate=None, point=None):
    clean, valid = _native_sample(value, skipna)
    lowers, uppers = [], []
    for prob in probs:
        if method == "qi":
            lower = clean.quantile((1 - prob) / 2, interpolation="linear")
            upper = clean.quantile((1 + prob) / 2, interpolation="linear")
        elif method == "ll":
            lower = clean.quantile(1 - prob, interpolation="linear")
            upper = pl.lit(float("inf"))
        else:
            lower = pl.lit(float("-inf"))
            upper = clean.quantile(prob, interpolation="linear")
        lowers.append(
            pl.when(valid).then(lower).otherwise(None).cast(pl.Float64)
        )
        uppers.append(
            pl.when(valid).then(upper).otherwise(None).cast(pl.Float64)
        )
    # Pack each aggregation once, then construct the output rows within the
    # list. Repeating the estimate expression in each struct reruns mode's UDF.
    offset = int(point is not None)
    count = len(probs)
    values = ([estimate] if offset else []) + lowers + uppers
    fields = {
        "lower": pl.element().slice(offset, count),
        "upper": pl.element().slice(offset + count, count),
        "prob": pl.lit(pl.Series(probs, dtype=pl.Float64)),
        "component": pl.lit(0, dtype=pl.Int64),
        "interval": pl.lit(method),
    }
    schema = _INTERVAL_SCHEMA
    if point is not None:
        fields.update(estimate=pl.element().first(), point=pl.lit(point))
        schema = _SUMMARY_SCHEMA
    return pl.concat_list(values).list.eval(
        pl.struct([fields[name].alias(name) for name in schema])
    )


def interval_summary(
    value: str | pl.Expr,
    *,
    method: str = "qi",
    prob: float | Sequence[float] = 0.95,
    skipna: bool = False,
    bw: str | float = "isj",
    max_modes: int = 10,
) -> pl.Expr:
    """Build an aggregation returning a list of interval structs.

    Parameters
    ----------
    value
        Column name or expression yielding numeric or Boolean draws.
    method
        ``"qi"``: equal-tailed interval; ``"ll"``: lower bound to infinity;
        ``"ul"``: negative infinity to upper bound; ``"hdi"``: potentially
        disjoint highest-density region; ``"hdci"``: shortest contiguous
        interval. Quantiles use linear interpolation. Density methods use
        ArviZ's ``multimodal`` and ``nearest`` algorithms, respectively.
        Density methods require a NumPy-compatible dtype; Polars Int128
        and Decimal are rejected.
    prob
        Probability or nonempty sequence in (0, 1], in output order.
    skipna
        Remove nulls and NaNs if true; otherwise propagate either to null
        bounds. Empty samples retain one null interval per probability.
    bw
        HDI KDE bandwidth: a positive number or an ArviZ rule (``"isj"``,
        ``"scott"``, ``"silverman"``, ``"experimental"``). Default ``"isj"``.
        Used only for continuous ``"hdi"``.
    max_modes
        Maximum number of HDI components, default 10 (ArviZ's default).

    Returns
    -------
    pl.Expr
        ``List(Struct)`` with Float64 ``lower``, ``upper``, ``prob``, Int64
        ``component``, and String ``interval``. Components are numbered
        from zero by increasing lower bound within each probability.
        Use standard ``explode`` and ``unnest`` to obtain flat rows.
    """
    probs = _validate_options(method, prob, bw, max_modes)
    value = _value_expr(value)
    if method in ("qi", "ll", "ul"):
        return _native_intervals(value, method, probs, skipna)
    return value.map_batches(
        lambda s: pl.Series(
            [
                _interval_rows(
                    _sample_array(s, skipna), method, probs, bw, max_modes
                )
            ],
            dtype=_INTERVAL_DTYPE,
        ),
        return_dtype=_INTERVAL_DTYPE,
        returns_scalar=True,
    )


def point_interval(
    value: str | pl.Expr,
    *,
    point: str = "median",
    interval: str = "qi",
    prob: float | Sequence[float] = 0.95,
    skipna: bool = False,
    bw: str | float = "isj",
    max_modes: int = 10,
) -> pl.Expr:
    """Build a combined point-and-interval aggregation expression.

    Parameters
    ----------
    value
        Column name or expression yielding numeric or Boolean draws.
    point
        ``"mean"``, ``"median"`` (default), or ``"mode"``; see
        [`point_summary`][polarbayes.point_summary] for dtype semantics.
    interval
        ``"qi"`` (default), ``"ll"``, ``"ul"``, ``"hdi"``, or ``"hdci"``.
    prob
        Probability or nonempty sequence in (0, 1], default 0.95.
    skipna
        Remove both nulls and NaNs if true; otherwise propagate missingness.
    bw
        Continuous HDI bandwidth, default ``"isj"``.
    max_modes
        Maximum HDI components, default 10. See
        [`interval_summary`][polarbayes.interval_summary] for interval options.

    Returns
    -------
    pl.Expr
        A ``List(Struct)`` aggregation with ``estimate``, ``lower``, ``upper``,
        ``prob``, ``component``, ``point``, and ``interval`` fields. There is
        one element per probability and disjoint interval component.

    Examples
    --------
    >>> import polars as pl
    >>> import polarbayes as pb
    >>> df = pl.DataFrame({"x": [0, 1, 2, 3, 4]})
    >>> df.select(pb.point_interval("x").alias("s")).explode("s").unnest("s").height
    1
    """
    probs = _validate_options(interval, prob, bw, max_modes)
    value = _value_expr(value)
    estimate = point_summary(value, method=point, skipna=skipna)
    if interval in ("qi", "ll", "ul"):
        return _native_intervals(
            value, interval, probs, skipna, estimate, point
        )

    def summarize(batch):
        # Both fields are scalar aggregations. Imploding preserves the sample
        # dtype; calculating the point outside Python keeps mean/median native.
        summaries = []
        for samples, estimate in zip(
            batch.struct.field("samples"),
            batch.struct.field("estimate"),
            strict=True,
        ):
            values = _sample_array(samples, skipna)
            rows = _interval_rows(values, interval, probs, bw, max_modes)
            for row in rows:
                row.update(estimate=estimate, point=point)
            summaries.append(rows)
        return pl.Series(summaries, dtype=_SUMMARY_DTYPE)

    return pl.struct(
        value.implode().alias("samples"), estimate.alias("estimate")
    ).map_batches(summarize, return_dtype=_SUMMARY_DTYPE, is_elementwise=True)


def summarize_frame(
    data: pl.DataFrame | pl.LazyFrame,
    *,
    value: str | pl.Expr,
    by: str | Sequence[str] | None = None,
    point: str = "median",
    interval: str = "qi",
    prob: float | Sequence[float] = 0.95,
    skipna: bool = False,
    bw: str | float = "isj",
    max_modes: int = 10,
) -> pl.DataFrame | pl.LazyFrame:
    """Summarize one value expression into flat rows, retaining grouping keys.

    Parameters
    ----------
    data
        Eager or lazy Polars frame. Lazy input is never collected.
    value
        Numeric or Boolean column name or expression to summarize.
    by
        Grouping column name(s). None (default) summarizes the entire frame.
        Null grouping keys are retained. Keys cannot use summary field names.
    point
        Point method, default ``"median"``.
    interval
        Interval method, default ``"qi"``.
    prob
        Probability or nonempty sequence of probabilities, default 0.95.
    skipna
        Remove nulls and NaNs if true; otherwise propagate missingness.
    bw
        Continuous HDI bandwidth, default ``"isj"``.
    max_modes
        Maximum HDI components, default 10. Statistical options are described
        in [`point_interval`][polarbayes.point_interval].

    Returns
    -------
    pl.DataFrame | pl.LazyFrame
        Same frame type as input. Grouping keys precede the seven summary
        columns. Each probability and HDI component gets a separate row.
    """
    if not isinstance(data, (pl.DataFrame, pl.LazyFrame)):
        raise TypeError("data must be a Polars DataFrame or LazyFrame")
    keys = [] if by is None else [by] if isinstance(by, str) else list(by)
    if len(set(keys)) != len(keys):
        raise ValueError("by must contain distinct column names")
    collisions = set(keys).intersection(_SUMMARY_SCHEMA)
    if collisions:
        raise ValueError(
            f"grouping columns conflict with summary fields: {sorted(collisions)}"
        )
    # The intermediate name is local to a select/aggregation and need only
    # avoid grouping keys; input columns with the same name are safe.
    name = "_polarbayes_summary"
    while name in keys:
        name += "_"
    expr = point_interval(
        value,
        point=point,
        interval=interval,
        prob=prob,
        skipna=skipna,
        bw=bw,
        max_modes=max_modes,
    ).alias(name)
    lazy = data.lazy()
    result = (
        lazy.group_by(keys, maintain_order=True).agg(expr)
        if keys
        else lazy.select(expr)
    )
    result = result.explode(name).unnest(name)
    return result.collect() if isinstance(data, pl.DataFrame) else result


def _summary_rows(values, point, interval, probs, skipna, bw, max_modes):
    values = _sample_array(values, skipna)
    if values is None:
        estimate = None
    elif point == "mode":
        estimate = _mode(values)
    elif point == "mean":
        estimate = float(np.mean(values, dtype=np.float64))
    else:
        estimate = float(np.median(values.astype(np.float64)))
    rows = _interval_rows(values, interval, probs, bw, max_modes)
    for row in rows:
        row.update(estimate=estimate, point=point)
    return rows


def _quantile_frame(samples, point, interval, probs, skipna):
    """Reduce all parameter slices together, preserving missing-sample rows."""
    if samples.dtype.kind not in "biuf":
        raise TypeError("summary values must be numeric or Boolean")
    values = samples.astype(np.float64, copy=False)
    missing = np.isnan(values)
    valid = (~missing).any(axis=1)
    if not skipna:
        valid &= ~missing.any(axis=1)
    count = len(probs)
    estimates = np.full(len(values), np.nan)
    lowers = np.full(
        (len(values), count), -np.inf if interval == "ul" else np.nan
    )
    uppers = np.full(
        (len(values), count), np.inf if interval == "ll" else np.nan
    )
    probabilities = np.asarray(probs)
    # Exclude invalid slices before reducing: all-NaN and empty samples should
    # produce nulls without triggering NumPy's empty-slice warnings.
    if valid.any():
        sample = values if valid.all() else values[valid]
        if point == "mean":
            reduce = np.nanmean if skipna else np.mean
        else:
            reduce = np.nanmedian if skipna else np.median
        estimates[valid] = reduce(sample, axis=1)
        quantile = np.nanquantile if skipna else np.quantile
        if interval == "qi":
            levels = np.concatenate(
                ((1 - probabilities) / 2, (1 + probabilities) / 2)
            )
            bounds = quantile(sample, levels, axis=1)
            lowers[valid] = bounds[:count].T
            uppers[valid] = bounds[count:].T
        elif interval == "ll":
            lowers[valid] = quantile(sample, 1 - probabilities, axis=1).T
        else:
            uppers[valid] = quantile(sample, probabilities, axis=1).T
    return (
        pl.DataFrame(
            {
                "estimate": np.repeat(estimates, count),
                "lower": lowers.ravel(),
                "upper": uppers.ravel(),
                "prob": np.tile(probabilities, len(values)),
                "component": np.zeros(len(values) * count, dtype=np.int64),
                "_valid": np.repeat(valid, count),
            }
        )
        .lazy()
        .with_columns(
            pl.when(pl.col("_valid"))
            .then(pl.col("estimate", "lower", "upper"))
            .otherwise(None),
            pl.lit(point).alias("point"),
            pl.lit(interval).alias("interval"),
        )
        .select(*_SUMMARY_SCHEMA)
    )


def summarize_draws(
    data: xr.DataTree | xr.Dataset,
    *,
    group: str = "posterior",
    var_names: str | Sequence[str] | None = None,
    filter_vars: str | None = None,
    coords: Mapping | None = None,
    sample_dims: str | Sequence[str] | None = None,
    point: str = "median",
    interval: str = "qi",
    prob: float | Sequence[float] = 0.95,
    skipna: bool = False,
    bw: str | float = "isj",
    max_modes: int = 10,
) -> pl.DataFrame:
    """Reduce xarray draws per variable before constructing a flat Polars frame.

    Parameters
    ----------
    data
        ArviZ DataTree or xarray Dataset containing sampled numeric draws.
    group
        DataTree group, default ``"posterior"``; ignored for Dataset input.
    var_names
        ArviZ variable selection, including ``~name`` exclusions.
    filter_vars
        None, ``"like"``, or ``"regex"``, passed to ArviZ's variable selection.
    coords
        Coordinate selection passed to xarray ``sel`` before reduction.
    sample_dims
        Dimensions to reduce. Defaults to the Dataset's ``sample_dims``
        attribute, then ArviZ's ``data.sample_dims`` rcParam (chain and draw).
        Each variable is reduced over the sample dimensions it contains.
    point
        Point method, default ``"median"``.
    interval
        Interval method, default ``"qi"``.
    prob
        Probability or nonempty sequence of probabilities, default 0.95.
    skipna
        Remove NaNs if true; otherwise propagate missingness.
    bw
        Continuous HDI bandwidth, default ``"isj"``.
    max_modes
        Maximum HDI components, default 10. See
        [`point_interval`][polarbayes.point_interval] for statistical semantics.

    Returns
    -------
    pl.DataFrame
        ``variable``, remaining dimension/coordinate columns, and the seven
        summary columns. Variables with unrelated dimensions are never
        broadcast together. Irrelevant coordinate columns contain nulls.
        Coordinates must not conflict with ``variable`` or summary fields.
    """
    if not isinstance(data, (xr.DataTree, xr.Dataset)):
        raise TypeError("data must be an xarray DataTree or Dataset")
    _validate_method(point, _POINTS, "point method")
    probs = _validate_options(interval, prob, bw, max_modes)
    dataset = az.convert_to_dataset(data, group=group).copy(deep=False)
    dims = sample_dims
    if dims is None:
        dims = dataset.attrs.get(
            "sample_dims", az.rcParams["data.sample_dims"]
        )
    dims = [dims] if isinstance(dims, str) else list(dims)
    if len(set(dims)) != len(dims):
        raise ValueError("sample_dims must contain distinct dimension names")
    dataset = az.extract(
        dataset,
        combined=False,
        sample_dims=dims,
        var_names=var_names,
        filter_vars=filter_vars,
        keep_dataset=True,
    )
    dataset = dataset.assign_coords(
        {
            dim: np.arange(size)
            for dim, size in dataset.sizes.items()
            if dim not in dims and dim not in dataset.coords
        }
    )
    # Scalar sel() turns a dimension coordinate into a Dataset-wide scalar.
    # Record relevance before selection so unrelated variables keep nulls,
    # and sample-dependent coordinates stay excluded after scalar selection.
    retained_coords = {
        variable: {
            name
            for name, coord in da.coords.items()
            if not set(coord.dims).intersection(dims) and name not in dims
        }
        for variable, da in dataset.data_vars.items()
    }
    if coords is not None:
        dataset = dataset.sel(coords)
    frames = []
    coordinate_names = []
    for variable, da in dataset.data_vars.items():
        remaining = [dim for dim in da.dims if dim not in dims]
        reduced = [dim for dim in da.dims if dim in dims]
        coordinates = {
            str(name): coord
            for name, coord in da.coords.items()
            if name in retained_coords[variable]
        }
        for dim in remaining:
            if dim not in coordinates:
                coordinates[dim] = xr.DataArray(
                    np.arange(da.sizes[dim]), dims=dim
                )
        collisions = set(coordinates).intersection(
            {"variable", *_SUMMARY_SCHEMA}
        )
        if collisions:
            raise ValueError(
                f"coordinates conflict with summary fields: {sorted(collisions)}"
            )
        for name in coordinates:
            if name not in coordinate_names:
                coordinate_names.append(name)
        # Only this variable's sample axes are flattened. Reduction takes place
        # before any conversion to Polars, avoiding a Cartesian draw table.
        shape = tuple(da.sizes[dim] for dim in remaining)
        samples = da.transpose(*remaining, *reduced).values.reshape(
            prod(shape), prod(da.sizes[dim] for dim in reduced)
        )
        if point in ("mean", "median") and interval in ("qi", "ll", "ul"):
            frame = _quantile_frame(samples, point, interval, probs, skipna)
            indices = np.repeat(np.arange(len(samples)), len(probs))
        else:
            rows, indices = [], []
            for index, sample in enumerate(samples):
                summary = _summary_rows(
                    sample, point, interval, probs, skipna, bw, max_modes
                )
                rows.extend(summary)
                indices.extend([index] * len(summary))
            frame = pl.DataFrame(rows, schema=_SUMMARY_SCHEMA).lazy()
        indices = np.asarray(indices, dtype=np.intp)
        positions = np.unravel_index(indices, shape) if shape else ()
        columns = [pl.lit(str(variable)).alias("variable")]
        for name, coord in coordinates.items():
            if coord.dims:
                values = coord.values[
                    tuple(
                        positions[remaining.index(dim)] for dim in coord.dims
                    )
                ]
            else:
                values = np.full(len(indices), coord.values, dtype=coord.dtype)
            columns.append(pl.Series(name, values))
        frames.append(frame.with_columns(columns))
    if not frames:
        return pl.DataFrame(schema={"variable": pl.String, **_SUMMARY_SCHEMA})
    return (
        pl.concat(frames, how="diagonal_relaxed")
        .select("variable", *coordinate_names, *_SUMMARY_SCHEMA)
        .collect()
    )
