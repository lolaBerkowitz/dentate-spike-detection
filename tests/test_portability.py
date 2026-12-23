import numpy as np
import pandas as pd
import pytest
import xarray as xr
from neuro_py.io import load_mat
from dentate_spikes import annotation, detection, demo, validation


def test_synthetic_controls():
    result = demo.run()
    np.testing.assert_allclose(result["without_reference"], [0.4, 1, 1.6])
    np.testing.assert_allclose(result["with_reference"], [0.4, 1.6])
    np.testing.assert_allclose(result["with_reference_and_ieds"], [0.4])


@pytest.mark.parametrize(
    "tag,enabled",
    [
        ({}, True),
        ({"RippleNoise": {"channels": []}}, True),
        ({"RippleNoise": {"channels": 2}}, False),
    ],
)
def test_missing_or_disabled_reference(monkeypatch, tag, enabled):
    monkeypatch.setattr(detection.loading, "load_channel_tags", lambda _: tag)

    monkeypatch.setattr(
        detection,
        "get_mapped_channels",
        lambda *a, **kw: pd.DataFrame({"channels": [0, 1]}),
    )

    def check(path, channel, noise, **kwargs):
        assert channel == 0 and noise is None
        return [], {}, 1000

    monkeypatch.setattr(detection, "find_event_peaks", check)
    with (
        pytest.warns(RuntimeWarning, match="rejection disabled"),
        pytest.raises(ValueError, match="No low-EMG"),
    ):
        detection.main("session", detection_channel=0, reject_noise=enabled)


def test_export_no_reference(tmp_path, monkeypatch):
    events = pd.DataFrame(
        dict(
            DS_label=[0, 1],
            cluster=[0, 1],
            start=[1.0, 2.0],
            stop=[1.02, 2.02],
            peak=[1.01, 2.01],
            amplitude=[4.0, 5.0],
            detection_channel=4,
            noise_channel=np.nan,
            is_mahal_outlier=[False, True],
        )
    )
    ds = xr.Dataset(
        {
            "lfp": xr.DataArray(
                0, coords={"basepath": str(tmp_path)}, attrs={"shank": 0}
            )
        },
        attrs={"noise_rejection_enabled": False, "peak_thresh": 2.75},
    )
    labeled = events.assign(DS_label="DS2", exclude_mahal_outlier=[False, True])
    monkeypatch.setattr(annotation, "label_cluster_averages", lambda **kwargs: labeled)
    annotation.annotate_event_clusters(event_metrics=events, ds=ds)
    saved = load_mat(str(tmp_path / f"{tmp_path.name}.DS2.events.mat"))["DS2"]
    assert int(saved["flagged"]) == 2
    info = saved["detectorinfo"]
    assert np.isnan(info["noise_channel"])
    assert not info["detectionparms"]["noise_rejection_enabled"]
    assert info["detectionparms"]["threshold"] == 2.75
    np.testing.assert_array_equal(info["detectionparms"]["filter_range"], [5, 50])


def test_validation_is_one_to_one():
    result = validation.compare_peaks([2, 1, 1.001], [1, 4], tolerance_s=0.01)
    assert result == dict(matched=1, extra=2, missed=1, precision=1 / 3, recall=0.5)
    assert np.isnan(validation.compare_peaks([], [], tolerance_s=0.01)["recall"])


def test_window_respects_lfp_clock(monkeypatch):
    from types import SimpleNamespace

    data = np.zeros((2, 1000))
    data[1, 500] = 7
    signal = SimpleNamespace(
        data=data,
        abscissa_vals=np.linspace(20, 21, 1000, endpoint=False),
        fs=1000,
        support=SimpleNamespace(data=[[20.0, 21.0]]),
    )
    monkeypatch.setattr(
        detection.loading, "LFPLoader", lambda **kw: SimpleNamespace(lfp=signal)
    )
    values, lags = detection.get_peak_window("session", [20.5], 0, chan_map=[1])
    assert values[0, np.argmin(np.abs(lags)), 0] == 7


def test_clean_tutorials():
    import json
    from pathlib import Path

    for path in Path("notebooks").glob("*.ipynb"):
        for cell in json.loads(path.read_text(encoding="utf8"))["cells"]:
            source = "".join(cell["source"])
            if cell["cell_type"] == "code":
                assert not cell["outputs"]
                compile(source, str(path), "exec")


def test_missing_ied_annotations_warn(tmp_path):
    with pytest.warns(RuntimeWarning, match="No IED annotation"):
        intervals = detection._load_ied_baseline_intervals(tmp_path)
    assert intervals.shape == (0, 2)
    assert detection.load_ied_events(tmp_path).empty


def test_ambiguous_noise_reference_requires_choice(monkeypatch):
    tags = {"RippleNoise": {"channels": [2, 3]}}
    monkeypatch.setattr(detection.loading, "load_channel_tags", lambda _: tags)
    with pytest.raises(ValueError, match="noise_channel"):
        detection.main("session", detection_channel=0)
