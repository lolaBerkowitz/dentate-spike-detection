"""Tests for dentate spike detection, channel mapping and clustering."""

import numpy as np
import pandas as pd
import pytest
from types import SimpleNamespace
from joblib import parallel_backend
from threadpoolctl import threadpool_limits

import dentate_spikes.detection as detect_events
from dentate_spikes import csd as CSD_tools


def test_channel_tag_and_explicit_index_use_different_bases():
    tags = {"Hil": {"channels": [3]}}
    resolve = detect_events._resolve_channel
    assert resolve(None, tags, "Hil", "detection_channel") == 2
    assert resolve(0, tags, "Hil", "detection_channel") == 0


@pytest.mark.parametrize("channels", [[], [1, 2], 0, 1.5])
def test_unusable_tag_suggests_override(monkeypatch, channels):
    monkeypatch.setattr(
        detect_events.loading,
        "load_channel_tags",
        lambda _: {"Mol": {"channels": channels}},
    )
    with pytest.raises(ValueError, match="Mol.*detection_channel"):
        detect_events.main("session", detection_layer="molecular")


def test_annotated_ied_exclusion_pads_bounds_and_keeps_properties_aligned():
    peaks = np.array([0.984, 0.985, 1.05, 1.115, 1.116, 2.0])
    properties = {
        "peak_heights": np.arange(6.0),
        "bounds": np.column_stack((peaks - 0.001, peaks + 0.001)),
    }
    ieds = pd.DataFrame({"start": [1.0], "stop": [1.1]})

    kept, kept_properties, excluded = detect_events._exclude_annotated_ied_peaks(
        peaks, properties, ieds, padding_s=0.015
    )

    np.testing.assert_allclose(kept, [0.984, 1.116, 2.0])
    np.testing.assert_array_equal(excluded, [False, True, True, True, False, False])
    np.testing.assert_allclose(kept_properties["peak_heights"], [0, 4, 5])
    np.testing.assert_allclose(kept_properties["bounds"][:, 0], kept - 0.001)


def test_sink_features_measure_contiguous_interpolated_half_maximum():
    lags = np.arange(-0.020, 0.021, 0.001)
    depths = np.array([0.0, 50.0, 100.0])
    csd = np.zeros((3, lags.size, 2))
    # A triangular inward sink with half-height crossings at +/- 4 ms.
    csd[1, :, 0] = -np.maximum(1 - np.abs(lags) / 0.008, 0)
    # A stronger but equally valid broad event verifies amplitude is descriptive.
    csd[1, :, 1] = -20 * np.maximum(1 - np.abs(lags) / 0.016, 0)

    result = detect_events.measure_csd_sink_features(
        csd, lags, depths, molecular_rows=[1], search_window_s=0.015
    )

    assert result.loc[0, "sink_peak"] == pytest.approx(1.0)
    assert result.loc[0, "sink_duration"] == pytest.approx(0.008)
    assert result.loc[1, "sink_peak"] == pytest.approx(20.0)
    assert result.loc[1, "sink_duration"] == pytest.approx(0.016)
    assert result.sink_duration_valid.all()
    assert result.sink_depth.eq(50.0).all()


def test_sink_duration_is_invalid_when_half_height_crossing_is_truncated():
    lags = np.arange(-0.005, 0.006, 0.001)
    csd = -np.ones((1, lags.size, 1))

    result = detect_events.measure_csd_sink_features(
        csd, lags, [25.0], molecular_rows=[0], search_window_s=0.005
    )

    assert result.loc[0, "sink_peak"] == pytest.approx(1.0)
    assert np.isnan(result.loc[0, "sink_duration"])
    assert not result.loc[0, "sink_duration_valid"]


def test_sink_features_select_depth_and_time_with_multiple_molecular_rows():
    lags = np.arange(-0.025, 0.026, 0.001)
    depths = np.array([0.0, 50.0, 100.0])
    # Include a strided event axis, as well as non-sorted molecular rows.
    csd = np.zeros((3, lags.size, 8))[:, :, ::2]
    csd[1, :, 0] = -np.maximum(1 - np.abs(lags) / 0.008, 0)
    csd[2, :, 0] = -2 * np.maximum(1 - np.abs(lags) / 0.016, 0)
    csd[1, :, 1] = -np.maximum(1 - np.abs(lags - 0.005) / 0.006, 0)
    # Stronger peaks outside the search window or molecular layer must not win.
    csd[2, 0, 1] = -100
    csd[0, :, 1] = -100
    csd[1, np.argmin(np.abs(lags)), 2] = np.nan

    result = detect_events.measure_csd_sink_features(
        csd, lags, depths, molecular_rows=[2, 1], search_window_s=0.015
    )

    np.testing.assert_allclose(result.sink_peak, [2, 1, np.nan, 0])
    np.testing.assert_allclose(result.sink_depth, [100, 50, np.nan, np.nan])
    np.testing.assert_allclose(result.sink_peak_lag[:2], [0, 0.005], atol=1e-12)
    np.testing.assert_allclose(result.sink_duration, [0.016, 0.006, np.nan, np.nan])
    np.testing.assert_array_equal(
        result.sink_duration_valid, [True, True, False, False]
    )


def test_shared_csd_kernel_preserves_cross_validated_event_estimates():
    coords = (np.arange(5) * 100.0)[:, None]
    values = np.random.default_rng(42).normal(size=(5, 41, 4))

    with parallel_backend("threading"), threadpool_limits(limits=1):
        reference = CSD_tools.compute_event_csd(values, coords)
        optimized = CSD_tools.compute_event_csd(values, coords, reuse_kernel=True)

    np.testing.assert_allclose(optimized, reference, rtol=1e-10, atol=1e-12)


def test_main_shared_kernel_preserves_metrics_and_dataset(monkeypatch):
    rng = np.random.default_rng(9)
    peaks = np.arange(24, dtype=float)
    lags = np.arange(-0.025, 0.026, 0.001)
    coords = np.arange(5) * 100.0
    profiles = rng.normal(size=(5, 24))
    profiles[1, :12] -= 4
    profiles[3, 12:] -= 4
    windows = profiles[:, None, :] * np.exp(-0.5 * (lags / 0.010) ** 2)[None, :, None]
    properties = {
        "peak_heights": np.ones(24) * 4,
        "filtered_peak_voltage": np.ones(24) * 40,
        "bounds": np.column_stack((peaks - 0.01, peaks + 0.01)),
        "duration": np.ones(24) * 0.02,
    }
    mapped = pd.DataFrame(
        {
            "channels": np.arange(5),
            "shank": np.zeros(5, dtype=int),
            "y": coords,
            "region": ["CA1slm", "DGmol", "DGmol", "DGg", "DGhil"],
        }
    )
    monkeypatch.setattr(detect_events.loading, "load_channel_tags", lambda _: {})
    monkeypatch.setattr(
        detect_events, "find_event_peaks", lambda *a, **kw: (peaks, properties, 1000)
    )
    monkeypatch.setattr(
        detect_events, "load_ied_events", lambda *a, **kw: pd.DataFrame()
    )
    monkeypatch.setattr(detect_events, "get_mapped_channels", lambda *a, **kw: mapped)
    monkeypatch.setattr(
        detect_events, "get_peak_window", lambda *a, **kw: (windows, lags)
    )
    monkeypatch.setattr(CSD_tools, "cross_validation", lambda *a, **kw: (100.0, 1e-6))
    select_model = detect_events.clustering.find_best_k
    monkeypatch.setattr(
        detect_events.clustering,
        "find_best_k",
        lambda *a, **kw: select_model(*a, **kw, max_k=2, n_init=1, cv_n_init=1),
    )
    with parallel_backend("threading"), threadpool_limits(limits=1):
        optimized_metrics, optimized_ds = detect_events.main(
            "session",
            detection_channel=0,
            noise_channel=4,
            n_components=2,
            plot_model=False,
            exclude_fast_sinks=False,
        )

        def per_event_reference(event_mat, coordinates, *, reuse_kernel):
            assert reuse_kernel is True
            return CSD_tools.compute_event_csd(
                event_mat, coordinates, reuse_kernel=False
            )

        monkeypatch.setattr(detect_events, "compute_event_csd", per_event_reference)
        reference_metrics, reference_ds = detect_events.main(
            "session",
            detection_channel=0,
            noise_channel=4,
            n_components=2,
            plot_model=False,
            exclude_fast_sinks=False,
        )

    pd.testing.assert_frame_equal(
        optimized_metrics, reference_metrics, rtol=1e-8, atol=1e-10
    )
    detect_events.xr.testing.assert_allclose(
        optimized_ds, reference_ds, rtol=1e-6, atol=1e-8
    )
    assert optimized_ds.attrs == reference_ds.attrs
    assert optimized_ds.recon_pca.dims == ("event", "grid_point")
    assert optimized_ds.sizes["component"] == len(
        optimized_ds.pca.attrs["explained_variance_ratio"]
    )


def test_fast_sink_filter_is_strict_and_does_not_use_sink_peak():
    features = pd.DataFrame(
        {
            "sink_peak": [1.0, 100.0, 1000.0, 10000.0],
            "sink_duration": [0.009, 0.010, 0.020, 0.001],
            "sink_duration_valid": [True, True, True, False],
        }
    )

    mask = detect_events._fast_sink_mask(features, threshold_s=0.010)

    np.testing.assert_array_equal(mask, [True, False, False, False])


@pytest.mark.parametrize(
    "layer, expected", [("hilar", [0.3]), ("molecular", [0.3, 0.7])]
)
def test_detection_layer_selects_polarities_and_preserves_noise_rejection(
    layer, expected
):
    fs = 1000
    times = np.arange(1000) / fs
    pulse = lambda center: np.exp(-0.5 * ((times - center) / 0.006) ** 2)
    # The final negative event coincides with a negative noise-channel peak.
    signal = 5 * pulse(0.3) - 6 * pulse(0.7) - 5 * pulse(0.9)
    normalized = np.vstack((signal, -5 * pulse(0.9)))
    peaks, properties = detect_events._detect_normalized_peaks(
        normalized,
        normalized * 10,
        times,
        fs,
        3,
        0.004,
        [(0, len(times))],
        detection_layer=layer,
    )
    np.testing.assert_allclose(peaks, expected)
    assert np.all(properties["peak_heights"] > 0)
    np.testing.assert_allclose(
        properties["filtered_peak_voltage"], [50] if layer == "hilar" else [50, -60]
    )
    assert np.all(properties["bounds"][:, 0] < peaks)
    assert np.all(properties["bounds"][:, 1] > peaks)


def test_invalid_detection_layer_fails_before_loading():
    with pytest.raises(ValueError, match="detection_layer"):
        detect_events.find_event_peaks(
            "missing-session", 0, 1, detection_layer="invalid"
        )


def test_get_mapped_channels_chooses_shank_with_most_non_bad_roi_channels(monkeypatch):
    probe_metadata = pd.DataFrame(
        {
            "channels": np.arange(7),
            "region": ["DG"] * 7,
            "shank": [0, 0, 0, 0, 1, 1, 1],
            "y": [0, 50, 100, 150, 0, 50, 100],
        }
    )
    monkeypatch.setattr(
        detect_events, "get_probe_metadata", lambda _basepath: probe_metadata
    )
    # CellExplorer tags are one-based: channels 1 and 2 exclude zero-based 0
    # and 1. Shank 0 has four raw ROI channels but only two usable channels.
    monkeypatch.setattr(
        detect_events.loading,
        "load_channel_tags",
        lambda _basepath: {"Bad": {"channels": np.array([1, 2])}},
    )

    mapped = detect_events.get_mapped_channels("session", roi="DG")

    assert mapped["shank"].eq(1).all()
    assert mapped["channels"].tolist() == [4, 5, 6]


def test_get_mapped_channels_prioritizes_distinct_roi_coverage(monkeypatch):
    """A shank with more requested layer types wins over more repeated rows."""
    probe_metadata = pd.DataFrame(
        {
            "channels": np.arange(13),
            "region": ["CA1slm"] * 5 + ["DGmol"] * 5 + ["CA1slm", "DGmol", "DGg"],
            "shank": [0] * 10 + [1] * 3,
            "y": [float(index * 20) for index in range(10)] + [0.0, 20.0, 40.0],
        }
    )
    monkeypatch.setattr(
        detect_events,
        "get_probe_metadata",
        lambda _basepath: probe_metadata,
    )
    monkeypatch.setattr(
        detect_events.loading,
        "load_channel_tags",
        lambda _basepath: {},
    )

    mapped = detect_events.get_mapped_channels(
        "session",
        roi=("CA1slm", "DGmol", "DGg", "DGhil"),
    )

    assert mapped["shank"].eq(1).all()
    assert mapped["channels"].tolist() == [10, 11, 12]


def test_rolling_mad_detects_ds_near_ied_without_using_ied_for_baseline(monkeypatch):
    """IED inflation hides a DS from global SD but not an IED-free local baseline."""
    fs = 1000
    times = np.arange(0, 20, 1 / fs)
    background = 0.25 * np.sin(2 * np.pi * 9 * times)
    background += 0.15 * np.sin(2 * np.pi * 23 * times)
    signal = background.copy()
    ied_times = np.arange(2.0, 20.0, 2.0)
    for ied_time in ied_times:
        signal += 50 * np.exp(-0.5 * ((times - ied_time) / 0.004) ** 2)
    ds_time = 10.05  # Within 100 ms of the IED at 10 s.
    signal += 5 * np.exp(-0.5 * ((times - ds_time) / 0.005) ** 2)
    noise = 0.2 * np.sin(2 * np.pi * 13 * times)
    lfp = np.column_stack((signal, noise))
    intervals = np.column_stack((ied_times - 0.01, ied_times + 0.01))

    monkeypatch.setattr(
        detect_events, "process_lfp", lambda _basepath: (lfp, times, fs)
    )
    monkeypatch.setattr(
        detect_events.loading,
        "load_emg",
        lambda _basepath: (None, None, SimpleNamespace(data=np.array([[0.0, 20.0]]))),
    )
    monkeypatch.setattr(
        detect_events,
        "in_intervals",
        lambda sample_times, _epoch: np.ones(len(sample_times), dtype=bool),
    )
    monkeypatch.setattr(
        detect_events,
        "apply_median_filter",
        lambda values, selected_channels: values[:, selected_channels],
    )
    monkeypatch.setattr(
        detect_events,
        "filter_signal",
        lambda values, *_args: values,
    )

    global_peaks, _, _ = detect_events.find_event_peaks(
        "session", 0, 1, threshold_method="global_sd"
    )
    local_peaks, properties, _ = detect_events.find_event_peaks(
        "session",
        0,
        1,
        threshold_method="rolling_mad",
        ied_intervals=intervals,
        rolling_window_s=10,
        rolling_step_s=0.5,
        ied_padding_s=0.1,
    )

    assert not np.any(np.abs(global_peaks - ds_time) < 0.005)
    assert np.any(np.abs(local_peaks - ds_time) < 0.005)
    assert len(properties["filtered_peak_voltage"]) == len(local_peaks)


def test_rolling_mad_baseline_stays_within_continuous_bouts():
    fs = 1000
    first = np.arange(0, 5, 1 / fs)
    second = np.arange(100, 105, 1 / fs)
    times = np.r_[first, second]
    waveform = 0.3 * np.sin(2 * np.pi * 10 * np.r_[first, second - 100])
    signal = np.vstack(
        (np.r_[waveform[: len(first)], waveform[len(first) :] + 20], waveform)
    )

    zscore, runs = detect_events._rolling_mad_zscore(
        signal,
        times,
        fs,
        np.empty((0, 2)),
        window_s=4,
        step_s=0.5,
        ied_padding_s=0.1,
    )

    assert runs == [(0, len(first)), (len(first), len(times))]
    assert abs(np.median(zscore[0, len(first) :])) < 0.1
    assert np.isfinite(zscore).all()
