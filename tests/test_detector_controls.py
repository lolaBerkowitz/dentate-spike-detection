"""Detector configuration checks using simulated channel and annotation metadata."""

import numpy as np
import pandas as pd
import pytest
import nelpy as nel
from scipy.io import savemat
from dentate_spikes import detection as d, selection


@pytest.fixture
def probe(monkeypatch):
    frame = pd.DataFrame(
        dict(
            channels=np.arange(10),
            y=np.arange(9, -1, -1) * 20,
            x=np.zeros(10),
            shank=0,
            region=[
                "DGmol",
                "DGmol",
                "DGg",
                "DGhil",
                "DGhil",
                "DGhil",
                "DGhil",
                "DGhil",
                "DGg",
                "DGmol",
            ],
        )
    )
    monkeypatch.setattr(
        d, "get_probe_metadata", lambda _: frame.sample(frac=1, random_state=42)
    )
    monkeypatch.setattr(
        d.loading, "load_channel_tags", lambda _: pytest.fail("tag read")
    )
    return frame


@pytest.mark.parametrize(
    "layout,limit,expected",
    [
        ("upper", 4, [0, 1, 2, 3, 4, 5, 6]),
        ("upper", 5, list(range(8))),
        ("above_hilar", 4, list(range(7))),
        ("through_hilar", 4, list(range(8))),
        ("both", 4, [0, 1, 2, 3, 4, 5, 6, 8, 9]),
        ("both", None, list(range(10))),
    ],
)
def test_physical_layout(probe, layout, limit, expected):
    mapped = d.get_mapped_channels(
        "session",
        use_channel_tags=False,
        csd_layout=layout,
        max_hilar_channels=limit,
        hilar_channel=7,
    )
    assert mapped.channels.tolist() == expected


def test_separate_bands(probe):
    grid = np.arange(181)
    rows = d._molecular_grid_rows(probe, grid, {})
    assert set(rows) == set(range(21)) | {180}
    assert d._molecular_grid_rows(probe, grid, {}, [9]).tolist() == [180]
    with pytest.warns(RuntimeWarning, match="DGg"):
        mapped = d.get_mapped_channels(
            "session", use_channel_tags=False, detection_channel=2, csd_layout="both"
        )
        selection.warn_layer(mapped, 2, "molecular")


def test_review_uses_manual_channels(probe):
    events = pd.DataFrame({"peak": [1.0]})
    events.attrs["channel_selection"] = dict(shank=0, bad_channels=[3, 5])
    layout = selection.review_layout(
        probe, events.copy(), "session", lambda _: pytest.fail("tag read")
    )
    assert set(layout.channels) == set(range(10)) - {3, 5}


def test_explicit_files_and_overlaps(tmp_path):
    for name, start in [("optoStim", 2.0), ("IED", 2.1)]:
        savemat(
            tmp_path / f"{tmp_path.name}.{name}.events.mat",
            {
                name: dict(
                    timestamps=np.array([[start, start + 0.2], [8.0, 9.0]]), flagged=[2]
                )
            },
        )
    tbl, source = selection.annotated_events(str(tmp_path), ["IED", "optoStim"], None)
    assert source == "IED+optoStim" and len(tbl) == 2
    kept, _, excluded = d._exclude_annotated_ied_peaks([1.0, 2.15, 3.0], {}, tbl, 0)
    assert kept.tolist() == [1.0, 3.0] and excluded.sum() == 1
    with pytest.raises(FileNotFoundError):
        selection.annotated_events(str(tmp_path), "typo", None)


def test_interval_objects():
    tbl, _ = selection.annotated_events("unused", nel.EpochArray([[5.0, 6.0]]), None)
    assert tbl.to_numpy().tolist() == [[5.0, 6.0]]
    with pytest.raises(ValueError):
        selection.annotated_events(
            "unused", pd.DataFrame({"start": [2], "stop": [1]}), None
        )


@pytest.mark.parametrize("enabled", [False, True])
def test_main_no_tags_and_independent_masks(probe, monkeypatch, enabled):
    monkeypatch.setattr(
        d, "load_ied_events", lambda *a, **k: pytest.fail("unexpected IED read")
    )

    def peaks(*a, **kw):
        assert kw["ied_padding_s"] == 0.25
        assert kw["ied_intervals"].tolist() == ([[1.0, 1.1]] if enabled else [])
        return np.array([1.12, 2.0]), {}, 1000

    monkeypatch.setattr(d, "find_event_peaks", peaks)

    class ReachedCSD(Exception):
        pass

    def windows(bp, p, **kw):
        assert p.tolist() == ([2.0] if enabled else [1.12, 2.0])
        assert 3 not in kw["chan_map"]
        raise ReachedCSD

    monkeypatch.setattr(d, "get_peak_window", windows)
    intervals = pd.DataFrame({"start": [1.0], "stop": [1.1]})
    with (
        pytest.warns(RuntimeWarning, match="rejection disabled"),
        pytest.raises(ReachedCSD),
    ):
        d.main(
            "unused",
            use_channel_tags=False,
            bad_channels=[3],
            detection_channel=7,
            noise_events=intervals if enabled else False,
            noise_baseline_padding_s=0.25,
            noise_exclusion_padding_s=0.03,
            csd_layout="through_hilar",
        )
