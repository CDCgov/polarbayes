"""Statistical and composition contracts for point-and-interval summaries."""

from itertools import product

import arviz_base as az
import numpy as np
import polars as pl
import pytest
import xarray as xr
from arviz_stats.base import array_stats
from polars.testing import assert_frame_equal

import polarbayes as pb
from polarbayes import summary

POINTS = ["mean", "median", "mode"]
INTERVALS = ["qi", "ll", "ul", "hdi", "hdci"]
FIELDS = [
    "estimate",
    "lower",
    "upper",
    "prob",
    "component",
    "point",
    "interval",
]
SAMPLES = np.random.default_rng(1984).normal(size=1000)


@pytest.mark.parametrize("point,interval", list(product(POINTS, INTERVALS)))
@pytest.mark.parametrize("prob", [0.8, [0.95, 0.5]])
def test_all_combinations(point, interval, prob):
    df = pl.DataFrame({"x": SAMPLES})
    result = pb.summarize_frame(
        df, value="x", point=point, interval=interval, prob=prob
    )
    assert result.columns == FIELDS
    for name in ["estimate", "lower", "upper", "prob"]:
        assert result.schema[name] == pl.Float64
    assert result.schema["component"] == pl.Int64
    assert result.schema["point"] == result.schema["interval"] == pl.String
    expected_point = {
        "mean": np.mean(SAMPLES),
        "median": np.median(SAMPLES),
        "mode": array_stats.mode(SAMPLES),
    }[point]
    np.testing.assert_allclose(result["estimate"], expected_point, rtol=1e-14)
    probs = [prob] if isinstance(prob, float) else prob
    assert result["prob"].unique(maintain_order=True).to_list() == probs
    assert result["point"].unique().to_list() == [point]
    assert result["interval"].unique().to_list() == [interval]
    for p in probs:
        actual = result.filter(pl.col("prob") == p)
        if interval in ("hdi", "hdci"):
            expected = array_stats.hdi(
                SAMPLES,
                p,
                method="multimodal" if interval == "hdi" else "nearest",
            ).reshape(-1, 2)
        elif interval == "qi":
            expected = [np.quantile(SAMPLES, [(1 - p) / 2, (1 + p) / 2])]
        elif interval == "ll":
            expected = [[np.quantile(SAMPLES, 1 - p), np.inf]]
        else:
            expected = [[-np.inf, np.quantile(SAMPLES, p)]]
        np.testing.assert_allclose(actual.select("lower", "upper"), expected)
        assert actual["component"].to_list() == list(range(actual.height))


@pytest.mark.parametrize(
    "interval,expected",
    [
        ("qi", [[1, 3], [0, 4]]),
        ("ll", [[2, np.inf], [0, np.inf]]),
        ("ul", [[-np.inf, 2], [-np.inf, 4]]),
    ],
)
def test_exact_quantiles(interval, expected):
    df = pl.DataFrame({"x": [0, 1, 2, 3, 4]})
    result = pb.summarize_frame(
        df, value="x", interval=interval, prob=[0.5, 1]
    )
    np.testing.assert_equal(
        result.select("lower", "upper").to_numpy(), expected
    )
    assert result["estimate"].to_list() == [2, 2]
    # Linear interpolation is observable with even-length samples.
    result = pb.summarize_frame(df.head(4), value="x", prob=0.5)
    assert result.select("lower", "upper").row(0) == (0.75, 2.25)


@pytest.mark.parametrize("point,interval", list(product(POINTS, INTERVALS)))
def test_grouped_and_lazy_expressions(point, interval):
    df = pl.DataFrame({"x": SAMPLES, "key": [None] * 500 + ["a"] * 500})
    options = {"point": point, "interval": interval, "prob": [0.5, 0.95]}
    eager = pb.summarize_frame(df, value=pl.col("x") + 1, by="key", **options)
    lazy = pb.summarize_frame(
        df.lazy(), value=pl.col("x") + 1, by=["key"], **options
    )
    assert isinstance(lazy, pl.LazyFrame)
    assert_frame_equal(eager, lazy.collect())
    assert eager["key"].unique().len() == 2
    expr = pb.point_interval(pl.col("x") + 1, **options).alias("s")
    assert df.select(expr).schema["s"].base_type() == pl.List
    grouped = (
        df.group_by("key", maintain_order=True)
        .agg(expr)
        .explode("s")
        .unnest("s")
    )
    assert_frame_equal(grouped, eager)
    # Also check composition with other independent aggregations.
    combined = df.group_by("key", maintain_order=True).agg(
        pb.point_summary("x", method=point).alias("p"),
        pb.interval_summary("x", method=interval, prob=[0.5, 0.95]).alias("i"),
        pb.point_interval("x", **options).alias("s"),
        pl.len().alias("n"),
    )
    assert combined["n"].to_list() == [500, 500]
    flat = combined.explode("s").unnest("s")
    np.testing.assert_allclose(flat["p"], flat["estimate"])
    intervals = combined.select("key", "i").explode("i").unnest("i")
    assert_frame_equal(intervals, flat.select(intervals.columns))


def test_hdi_disjoint_vs_contiguous_and_options():
    rng = np.random.default_rng(143)
    values = np.concatenate(
        [rng.normal(-8, 0.3, 2000), rng.normal(8, 0.3, 2000)]
    )
    df = pl.DataFrame({"x": values})
    hdi = pb.summarize_frame(df, value="x", interval="hdi", prob=[0.8, 0.5])
    for group in hdi.partition_by("prob"):
        assert group.height == 2
        assert group["component"].to_list() == [0, 1]
        assert group["upper"][0] < 0 < group["lower"][1]
    hdci = pb.summarize_frame(df, value="x", interval="hdci", prob=0.8)
    assert hdci.height == 1
    assert hdci["lower"][0] < 0 < hdci["upper"][0]
    for bw in [0.2, "silverman"]:
        actual = pb.summarize_frame(
            df, value="x", interval="hdi", prob=0.8, bw=bw
        )
        expected = array_stats.hdi(values, 0.8, method="multimodal", bw=bw)
        np.testing.assert_equal(actual.select("lower", "upper"), expected)
    with pytest.warns(UserWarning, match="modes"):
        limited = pb.summarize_frame(
            df, value="x", interval="hdi", prob=0.8, max_modes=1
        )
    assert limited.height == 1


@pytest.mark.parametrize(
    "dtype",
    [
        pl.Int8,
        pl.Int16,
        pl.Int32,
        pl.Int64,
        pl.UInt8,
        pl.UInt16,
        pl.UInt32,
        pl.UInt64,
        pl.Float32,
        pl.Float64,
        pl.Boolean,
    ],
)
@pytest.mark.parametrize("interval", ["hdi", "hdci"])
def test_dtype_preserved_for_arviz(dtype, interval):
    values = (
        [False, True, True, False, True]
        if dtype == pl.Boolean
        else [0, 1, 1, 1, 5, 5, 5, 9]
    )
    series = pl.Series("x", values, dtype=dtype)
    result = pb.summarize_frame(
        series.to_frame(), value="x", point="mode", interval=interval, prob=0.7
    )
    expected = array_stats.hdi(
        series.to_numpy(),
        0.7,
        method="multimodal" if interval == "hdi" else "nearest",
    )
    np.testing.assert_equal(
        result.select("lower", "upper"), expected.reshape(-1, 2)
    )
    np.testing.assert_equal(
        result["estimate"], array_stats.mode(series.to_numpy())
    )


@pytest.mark.parametrize(
    "dtype", [pl.Int128, pl.Decimal(precision=10, scale=1)]
)
@pytest.mark.parametrize("values", [[0, 1, 1, 3], [None]])
@pytest.mark.parametrize("skipna", [False, True])
@pytest.mark.parametrize(
    "summarize,options",
    [
        pytest.param(pb.point_summary, {"method": "mode"}, id="mode"),
        pytest.param(pb.interval_summary, {"method": "hdi"}, id="hdi"),
        pytest.param(pb.interval_summary, {"method": "hdci"}, id="hdci"),
        pytest.param(pb.point_interval, {"point": "mode"}, id="mode-qi"),
        pytest.param(pb.point_interval, {"interval": "hdi"}, id="median-hdi"),
        pytest.param(
            pb.point_interval, {"interval": "hdci"}, id="median-hdci"
        ),
    ],
)
def test_unsupported_arviz_dtypes_raise_type_error(
    dtype, values, skipna, summarize, options
):
    frame = pl.DataFrame({"x": pl.Series(values, dtype=dtype)})
    expr = summarize("x", skipna=skipna, **options)

    with pytest.raises(TypeError, match="NumPy-compatible") as error:
        frame.lazy().select(expr).collect()

    assert str(dtype) in str(error.value)


def test_mode_ties_and_dtype_semantics():
    df = pl.DataFrame({"x": [0, 1, 2, 3]})
    assert df.select(pb.point_summary("x", method="mode")).item() == 0
    assert df.select(
        pb.point_summary(pl.col("x").cast(pl.Float64), method="mode")
    ).item() == array_stats.mode(df["x"].cast(pl.Float64).to_numpy())
    assert (
        df.select(
            pb.point_summary(pl.col("x").cast(pl.Float64), method="mode")
        ).item()
        != 0
    )


@pytest.mark.parametrize("point,interval", list(product(POINTS, INTERVALS)))
@pytest.mark.parametrize(
    "values", [[], [None], [np.nan], [None, np.nan], [1, None, np.nan]]
)
@pytest.mark.parametrize("skipna", [False, True])
def test_missing_and_empty(point, interval, values, skipna):
    df = pl.DataFrame({"x": pl.Series(values, dtype=pl.Float64)})
    result = pb.summarize_frame(
        df,
        value="x",
        point=point,
        interval=interval,
        prob=[0.5, 0.95],
        skipna=skipna,
    )
    assert result.height == 2
    assert result["prob"].to_list() == [0.5, 0.95]
    if skipna and 1 in values:
        assert result["estimate"].to_list() == [1, 1]
        assert result["lower"].null_count() == 0
        assert result["upper"].null_count() == 0
    else:
        assert result["estimate"].null_count() == 2
        assert result["lower"].null_count() == 2
        assert result["upper"].null_count() == 2
    lazy = pb.summarize_frame(
        df.lazy(),
        value="x",
        point=point,
        interval=interval,
        prob=[0.5, 0.95],
        skipna=skipna,
    )
    assert_frame_equal(result, lazy.collect())


@pytest.mark.parametrize("interval", INTERVALS)
def test_grouped_missing_and_empty(interval):
    df = pl.DataFrame(
        {"g": ["a", "a", "b", "b"], "x": [1.0, np.nan, None, None]}
    )
    result = pb.summarize_frame(
        df, value="x", by="g", interval=interval, skipna=True
    )
    assert result["estimate"].to_list() == [1, None]
    assert result["lower"][1] is None
    assert result["upper"][1] is None
    assert (
        pb.summarize_frame(
            df.head(0), value="x", by="g", interval=interval
        ).height
        == 0
    )
    assert pb.summarize_frame(
        pl.DataFrame({"x": [None, None]}), value="x", interval=interval
    ).row(0)[:3] == (None, None, None)


@pytest.mark.parametrize("point,interval", list(product(POINTS, INTERVALS)))
@pytest.mark.parametrize("values", [[3.5], [3.5] * 5, [2], [2] * 5])
def test_singletons_constants_and_full_probability(point, interval, values):
    result = pb.summarize_frame(
        pl.DataFrame({"x": values}),
        value="x",
        point=point,
        interval=interval,
        prob=[0.7, 1],
    )
    assert result["estimate"].to_list() == [values[0]] * 2
    if interval in ["qi", "hdi", "hdci"]:
        assert (
            result["lower"].to_list()
            == result["upper"].to_list()
            == [values[0]] * 2
        )


@pytest.mark.parametrize("interval", INTERVALS)
def test_full_probability_nonconstant(interval):
    result = pb.summarize_frame(
        pl.DataFrame({"x": SAMPLES}), value="x", interval=interval, prob=1
    )
    assert result.height >= 1
    assert result["lower"].null_count() == result["upper"].null_count() == 0
    if interval in ["qi", "hdci"]:
        assert result.select("lower", "upper").row(0) == (
            SAMPLES.min(),
            SAMPLES.max(),
        )


@pytest.mark.parametrize(
    "prob",
    [
        0,
        -0.1,
        1.1,
        [],
        [0.5, 0],
        [np.nan],
        np.inf,
        "0.9",
        None,
        True,
        [False],
        [[0.5]],
    ],
)
def test_invalid_probabilities(prob):
    for func in [pb.interval_summary, pb.point_interval]:
        with pytest.raises(ValueError, match="prob"):
            func("x", prob=prob)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"point": "bad"},
        {"interval": "bad"},
        {"max_modes": 0},
        {"max_modes": 1.2},
        {"max_modes": True},
        {"bw": "bad"},
        {"bw": -1},
        {"bw": np.nan},
    ],
)
def test_invalid_methods_and_options(kwargs):
    with pytest.raises(ValueError):
        pb.point_interval("x", **kwargs)
    with pytest.raises(ValueError):
        pb.summarize_draws(xr.Dataset(), **kwargs)


@pytest.mark.parametrize("point,interval", list(product(POINTS, INTERVALS)))
@pytest.mark.parametrize("values", [["1", "2"], ["a", "b"]])
def test_nonnumeric_rejected(point, interval, values):
    with pytest.raises((TypeError, pl.exceptions.InvalidOperationError)):
        pb.summarize_frame(
            pl.DataFrame({"x": values}),
            value="x",
            point=point,
            interval=interval,
        )


@pytest.mark.parametrize(
    "dtype", [pl.Date, pl.Datetime("us"), pl.Duration("us")]
)
@pytest.mark.parametrize("method", POINTS)
def test_point_summary_rejects_temporal_values(dtype, method):
    frame = pl.DataFrame({"x": pl.Series([0, 1]).cast(dtype)})

    with pytest.raises((TypeError, pl.exceptions.InvalidOperationError)):
        frame.select(pb.point_summary("x", method=method))


def test_names_and_input_validation():
    df = pl.DataFrame({"estimate": [1, 2], "_polarbayes_summary": [3, 4]})
    assert pb.summarize_frame(df, value="estimate")["estimate"].to_list() == [
        1.5
    ]
    assert (
        pb.summarize_frame(
            df, value="estimate", by="_polarbayes_summary"
        ).height
        == 2
    )
    for key in FIELDS:
        with pytest.raises(ValueError, match="conflict"):
            pb.summarize_frame(df, value="estimate", by=key)
    with pytest.raises(ValueError, match="distinct"):
        pb.summarize_frame(df, value="estimate", by=["x", "x"])
    with pytest.raises(TypeError, match="value"):
        pb.point_interval(4)
    with pytest.raises(TypeError, match="data"):
        pb.summarize_frame([], value="x")
    with pytest.raises(TypeError, match="data"):
        pb.summarize_draws(df)


@pytest.fixture
def draws():
    rng = np.random.default_rng(981)
    return xr.Dataset(
        {
            "mu": (("chain", "draw"), rng.normal(size=(2, 100))),
            "theta": (
                ("chain", "draw", "school"),
                rng.normal(size=(2, 100, 2)),
            ),
            "count": (
                ("chain", "draw", "city"),
                rng.integers(0, 6, (2, 100, 3)),
            ),
            "fixed": ((), 3.0),
            "one_chain": (("draw",), rng.normal(size=100)),
        },
        coords={"school": ["a", "b"], "city": ["x", "y", "z"]},
    )


@pytest.mark.parametrize("point,interval", list(product(POINTS, INTERVALS)))
def test_direct_vs_frame(draws, point, interval):
    result = pb.summarize_draws(
        draws, point=point, interval=interval, prob=[0.5, 0.95]
    )
    assert result.columns == ["variable", "school", "city", *FIELDS]
    expected_sizes = {
        "mu": 1,
        "theta": 2,
        "count": 3,
        "fixed": 1,
        "one_chain": 1,
    }
    for name, n_coords in expected_sizes.items():
        actual = result.filter(pl.col("variable") == name)
        da = draws[name]
        grouping = [d for d in da.dims if d not in ["chain", "draw"]]
        frames = []
        for index in np.ndindex(*(da.sizes[d] for d in grouping)):
            selection = dict(zip(grouping, index, strict=True))
            values = da.isel(selection).values.ravel()
            part = pb.summarize_frame(
                pl.DataFrame({"x": values}),
                value="x",
                point=point,
                interval=interval,
                prob=[0.5, 0.95],
            )
            frames.append(part)
        expected = pl.concat(frames)
        assert_frame_equal(actual.select(FIELDS), expected)
        assert actual.height >= n_coords * 2
        if name != "theta":
            assert actual["school"].null_count() == actual.height
        if name != "count":
            assert actual["city"].null_count() == actual.height
    assert draws.attrs == {}  # ArviZ extraction must not mutate input attrs.


def test_direct_selection_groups_coords_and_auxiliary(draws):
    draws = draws.assign_coords(
        label=("school", ["Alpha", "Beta"]), version="v1"
    )
    tree = xr.DataTree.from_dict({"posterior": draws, "prior": draws + 10})
    result = pb.summarize_draws(
        tree,
        group="prior",
        var_names=["mu", "theta"],
        coords={"school": ["b"]},
    )
    assert result["variable"].to_list() == ["mu", "theta"]
    assert result["school"].to_list() == [None, "b"]
    assert result["label"].to_list() == [None, "Beta"]
    assert result["version"].to_list() == ["v1", "v1"]
    scalar = pb.summarize_draws(
        tree,
        var_names=["mu", "theta"],
        coords={"school": "b", "chain": 0},
    )
    assert scalar["school"].to_list() == [None, "b"]
    assert scalar["label"].to_list() == [None, "Beta"]
    assert "chain" not in scalar.columns
    expected = np.median(draws["theta"].sel(school="b").values + 10)
    assert (
        result.filter(pl.col("variable") == "theta")["estimate"][0] == expected
    )
    selected = pb.summarize_draws(tree, var_names="th", filter_vars="like")
    assert selected["variable"].unique().to_list() == ["theta"]
    selected = pb.summarize_draws(tree, var_names="^m", filter_vars="regex")
    assert selected["variable"].unique().to_list() == ["mu"]
    selected = pb.summarize_draws(tree, var_names="~theta")
    assert "theta" not in selected["variable"]
    assert pb.summarize_draws(tree, var_names=[]).is_empty()
    with pytest.raises(KeyError):
        pb.summarize_draws(tree, var_names="absent")
    with pytest.raises(ValueError, match="absent"):
        pb.summarize_draws(tree, group="absent")


def test_direct_custom_sample_dimensions_and_unlabeled_coords():
    data = xr.Dataset({"x": (("sample", "k"), np.arange(12).reshape(4, 3))})
    explicit = pb.summarize_draws(data, sample_dims="sample")
    assert explicit["k"].to_list() == [0, 1, 2]
    assert explicit["estimate"].to_list() == [4.5, 5.5, 6.5]
    data.attrs["sample_dims"] = ["sample"]
    assert_frame_equal(explicit, pb.summarize_draws(data))
    with az.rc_context({"data.sample_dims": ["sample"]}):
        assert_frame_equal(
            explicit,
            pb.summarize_draws(xr.Dataset({"x": data["x"]})),
        )
    stacked = xr.Dataset(
        {"x": (("chain", "draw"), np.arange(6).reshape(2, 3))}
    ).stack(sample=("chain", "draw"))
    stacked.attrs["sample_dims"] = ["sample"]
    assert pb.summarize_draws(stacked)["estimate"].to_list() == [2.5]
    with pytest.raises(ValueError, match="sample_dims"):
        pb.summarize_draws(data, sample_dims="absent")


@pytest.mark.parametrize("interval", INTERVALS)
def test_direct_missing_empty_and_bool(interval):
    data = xr.Dataset({"x": (("chain", "draw"), [[1.0, np.nan]])})
    result = pb.summarize_draws(data, interval=interval, prob=[0.5, 1])
    assert result["estimate"].null_count() == 2
    result = pb.summarize_draws(
        data, interval=interval, prob=[0.5, 1], skipna=True
    )
    assert result["estimate"].to_list() == [1, 1]
    empty = pb.summarize_draws(data.isel(draw=[]), interval=interval)
    assert empty["estimate"].to_list() == [None]
    boolean = xr.Dataset({"x": (("chain", "draw"), [[True, False, True]])})
    assert pb.summarize_draws(boolean, interval=interval).height >= 1


def test_direct_coordinate_collisions_and_multidimensional_coords():
    data = xr.Dataset(
        {
            "x": (
                ("chain", "draw", "i", "j"),
                np.arange(24).reshape(1, 4, 2, 3),
            )
        },
        coords={
            "label": (("i", "j"), np.arange(6).reshape(2, 3)),
            "when": (
                "i",
                np.array(["2025-01-01", "2025-02-01"], dtype="datetime64[ns]"),
            ),
        },
    )
    result = pb.summarize_draws(data)
    assert result.height == 6
    assert result["label"].to_list() == list(range(6))
    assert result.schema["when"] == pl.Datetime("ns")
    for name in ["variable", *FIELDS]:
        with pytest.raises(ValueError, match="conflict"):
            pb.summarize_draws(data.assign_coords({name: "conflict"}))


@pytest.mark.parametrize("point", ["mean", "median"])
def test_float32_reductions_use_float64(point):
    values = np.array(
        [1.0, 1.0 + 2**-23, 2.0 + 2**-22, 5.0 + 2**-21], dtype=np.float32
    )
    frame = pl.DataFrame({"x": values})
    result = pb.summarize_frame(frame, value="x", point=point, prob=0.5)
    numeric = values.astype(np.float64)
    expected_point = (
        np.mean(numeric) if point == "mean" else np.median(numeric)
    )
    assert result["estimate"].item() == expected_point
    np.testing.assert_equal(
        result.select("lower", "upper").row(0),
        np.quantile(numeric, [0.25, 0.75]),
    )
    direct = pb.summarize_draws(
        xr.Dataset({"x": (("chain", "draw"), values[None, :])}),
        point=point,
        prob=0.5,
    )
    assert_frame_equal(direct.select(FIELDS), result, check_exact=True)


@pytest.mark.parametrize("interval", INTERVALS)
def test_nullable_discrete_samples_and_repeated_probabilities(interval):
    values = pl.Series("x", [0, 0, 1, 1, 1, 5, 5, 5, 8, None], dtype=pl.Int32)
    options = {
        "point": "mode",
        "interval": interval,
        "prob": [0.7, 0.5, 0.7],
        "skipna": True,
    }
    result = pb.summarize_frame(values.to_frame(), value="x", **options)
    expected = pb.summarize_frame(
        values.drop_nulls().to_frame(), value="x", **options
    )
    assert_frame_equal(result, expected)
    middle = result["prob"].to_list().index(0.5)
    assert result["prob"][:middle].to_list() == [0.7] * middle
    assert result["prob"][-1] == 0.7


@pytest.mark.parametrize("interval", INTERVALS)
def test_direct_agrees_with_gathered(draws, interval):
    gathered = pb.gather_draws(draws, var_names=["mu", "theta"])
    frame = pb.summarize_frame(
        gathered, value="value", by=["variable", "school"], interval=interval
    )
    direct = pb.summarize_draws(
        draws, var_names=["mu", "theta"], interval=interval
    )
    assert_frame_equal(frame, direct)


@pytest.mark.parametrize("point,interval", list(product(POINTS, INTERVALS)))
def test_separate_column_expression_aggregations(point, interval):
    frame = pl.DataFrame(
        {"x": [0.0, 1.0, 2.0], "y": [3.0, 4.0, 5.0], "g": ["a", "a", "b"]}
    )
    exprs = [
        pb.point_interval(name, point=point, interval=interval).alias(name)
        for name in ["x", "y"]
    ]
    for data in [frame, frame.lazy()]:
        selected = data.select(exprs)
        grouped = data.group_by("g").agg(exprs)
        if isinstance(data, pl.LazyFrame):
            selected, grouped = selected.collect(), grouped.collect()
        assert selected.height == 1
        assert grouped.height == 2
        assert selected.schema["x"] == selected.schema["y"]


@pytest.mark.parametrize("interval", INTERVALS)
@pytest.mark.parametrize("lazy", [False, True])
@pytest.mark.parametrize("grouped", [False, True])
def test_mode_runs_once_per_sample(monkeypatch, interval, lazy, grouped):
    calls = []
    original = summary._mode

    def mode(values):
        calls.append(values)
        return original(values)

    monkeypatch.setattr(summary, "_mode", mode)
    frame = pl.DataFrame(
        {"x": [0.0, 1.0, 2.0, 3.0], "g": [None, None, "a", "a"]}
    )
    data = frame.lazy() if lazy else frame
    expr = pb.point_interval(
        "x", point="mode", interval=interval, prob=[0.5, 0.8, 0.5]
    ).alias("s")
    result = data.group_by("g").agg(expr) if grouped else data.select(expr)
    if lazy:
        assert not calls
        result = result.collect(engine="streaming")
    assert len(calls) == (2 if grouped else 1)
    assert result.height == (2 if grouped else 1)


@pytest.mark.parametrize("point", ["mean", "median"])
@pytest.mark.parametrize("interval", ["qi", "ll", "ul"])
@pytest.mark.parametrize("skipna", [False, True])
@pytest.mark.parametrize("draws", [0, 1, 7])
@pytest.mark.filterwarnings("error::RuntimeWarning")
def test_vectorized_draws_with_missing_and_reordered_axes(
    point, interval, skipna, draws
):
    values = np.arange(3 * draws * 2 * 2, dtype=np.float32).reshape(
        3, draws, 2, 2
    )
    if draws:
        values[0, 0, 0, 0] = np.nan
        values[1, :, 0, :] = np.nan
        values[2, :, 1, :] = 3.5
    data = xr.Dataset(
        {"x": (("i", "draw", "j", "chain"), values)},
        coords={
            "i": [10, 20, 30],
            "j": ["a", "b"],
            "label": (("j", "i"), [["a1", "a2", "a3"], ["b1", "b2", "b3"]]),
        },
    )
    options = {
        "point": point,
        "interval": interval,
        "skipna": skipna,
        "prob": [0.8, 0.5, 0.8, 1],
    }
    actual = pb.summarize_draws(data, **options)
    expected = pl.concat(
        [
            pb.summarize_frame(
                pl.DataFrame({"x": values[i, :, j, :].ravel()}),
                value="x",
                **options,
            )
            for i, j in np.ndindex(3, 2)
        ]
    )
    assert_frame_equal(actual.select(FIELDS), expected)
    assert actual["i"].to_list() == [10] * 8 + [20] * 8 + [30] * 8
    assert actual["j"].to_list() == (["a"] * 4 + ["b"] * 4) * 3
    assert actual["label"].to_list() == [
        label
        for label in ["a1", "b1", "a2", "b2", "a3", "b3"]
        for _ in range(4)
    ]


@pytest.mark.parametrize("point,interval", list(product(POINTS, INTERVALS)))
def test_direct_empty_parameter_dimension(point, interval):
    data = xr.Dataset(
        {"x": (("draw", "i"), np.empty((3, 0)))},
        coords={"i": np.array([], dtype=np.int64)},
    )
    result = pb.summarize_draws(
        data, sample_dims="draw", point=point, interval=interval
    )
    assert result.is_empty()
    assert result.columns == ["variable", "i", *FIELDS]
    assert result.schema["i"] == pl.Int64
    assert result.schema["estimate"] == pl.Float64
