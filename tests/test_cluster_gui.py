from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from scipy.io import loadmat

from dentate_spikes import annotation as cluster_GUI


class _FakeEpochArray:
    def __init__(self, data):
        self.data = np.asarray(data)
        self.was_merged = False

    def merge(self, *, gap):
        self.gap = gap
        self.was_merged = True
        return self


def test_hilar_cluster_loader_uses_only_event_windows_and_hil_shank(monkeypatch):
    event_metrics = pd.DataFrame(
        {
            "DS_label": [0, 0, 1],
            "peak": [1.0, 2.0, 3.0],
            "is_mahal_outlier": [False, True, False],
        }
    )
    probe_layout = pd.DataFrame(
        {
            "channels": [0, 1, 2, 3, 4, 5],
            "shank": [0, 0, 0, 1, 1, 1],
            "y": [40.0, 0.0, -40.0, 40.0, 0.0, -40.0],
        }
    )
    loader_call = {}
    peth_calls = []
    fake_lfp = object()

    monkeypatch.setattr(cluster_GUI.nel, "EpochArray", _FakeEpochArray)
    monkeypatch.setattr(
        cluster_GUI.npy.io,
        "load_probe_layout",
        lambda _basepath: probe_layout,
    )
    monkeypatch.setattr(
        cluster_GUI.npy.io,
        "load_channel_tags",
        lambda _basepath: {
            "Hil": {"channels": np.array([5])},
            "Bad": {"channels": np.array([6])},
        },
    )
    monkeypatch.setattr(
        cluster_GUI.npy.io,
        "loadXML",
        lambda _basepath: (6, 1000.0, 30000.0, {}),
    )

    def fake_lfp_loader(**kwargs):
        loader_call.update(kwargs)
        return fake_lfp

    def fake_peth(*, data, events, window):
        peth_calls.append((data, events.copy(), window))
        return pd.DataFrame(
            np.ones((5, 2)),
            index=np.linspace(window[0], window[1], 5),
        )

    monkeypatch.setattr(cluster_GUI.npy.io, "LFPLoader", fake_lfp_loader)
    monkeypatch.setattr(cluster_GUI.npy.process, "peth", fake_peth)

    averages, layout, counts = cluster_GUI._load_hilar_cluster_averages(
        event_metrics,
        basepath="session",
        exclude_outliers=True,
        window=(-0.1, 0.1),
    )

    assert loader_call["channels"] == [3, 4]
    assert loader_call["ext"] == "lfp"
    assert loader_call["epoch"].was_merged
    assert loader_call["epoch"].gap == pytest.approx(2 / 1000)
    np.testing.assert_allclose(
        loader_call["epoch"].data,
        [[0.898, 1.102], [2.898, 3.102]],
    )
    assert layout["channels"].tolist() == [3, 4]
    assert counts == {0: 1, 1: 1}
    assert list(averages) == [0, 1]
    assert all(average.columns.tolist() == [3, 4] for average in averages.values())
    np.testing.assert_allclose(peth_calls[0][1], [1.0])
    np.testing.assert_allclose(peth_calls[1][1], [3.0])
    assert all(call[0] is fake_lfp for call in peth_calls)
    assert all(call[2] == [-0.1, 0.1] for call in peth_calls)


def test_hilar_cluster_loader_requires_100_ms_on_each_side():
    event_metrics = pd.DataFrame({"DS_label": [0], "peak": [1.0]})

    with pytest.raises(ValueError, match="at least 100 ms"):
        cluster_GUI._load_hilar_cluster_averages(
            event_metrics,
            basepath="session",
            exclude_outliers=False,
            window=(-0.05, 0.1),
        )


def test_outlier_exclusion_mask_can_select_specific_clusters():
    metrics = pd.DataFrame(
        {
            "DS_label": [0, 0, 1, 1],
            "is_mahal_outlier": [False, True, True, False],
        }
    )

    mask = cluster_GUI._outlier_exclusion_mask(metrics, {0: True, 1: False})

    np.testing.assert_array_equal(mask, [False, True, False, False])


def test_cancel_annotation_saves_nothing(monkeypatch):
    monkeypatch.setattr(cluster_GUI, "label_cluster_averages", lambda **kwargs: None)
    assert (
        cluster_GUI.annotate_event_clusters(
            event_metrics=pd.DataFrame(), ds=xr.Dataset()
        )
        is None
    )


def test_annotation_checks_all_output_names_before_saving(monkeypatch, tmp_path):
    labeled = pd.DataFrame({"DS_label": ["DS1", "DS2"]})
    monkeypatch.setattr(cluster_GUI, "label_cluster_averages", lambda **kwargs: labeled)
    ds = xr.Dataset(
        {"lfp": xr.DataArray(0, coords={"basepath": str(tmp_path)}, attrs={"shank": 0})}
    )
    (tmp_path / f"{tmp_path.name}.DS2.events.mat").touch()
    with pytest.raises(FileExistsError, match="DS2"):
        cluster_GUI.annotate_event_clusters(event_metrics=labeled, ds=ds)
    assert not (tmp_path / f"{tmp_path.name}.DS1.events.mat").exists()


def test_annotate_event_clusters_flags_only_user_selected_outliers(monkeypatch):
    labeled = pd.DataFrame(
        {
            "DS_label": ["DS2", "DS2", "DS2"],
            "sink_peak": [10.0, 20.0, 30.0],
            "sink_depth": [40.0, 50.0, 60.0],
            "sink_duration": [0.01, 0.02, 0.03],
            "sink_peak_lag": [-0.001, 0.0, 0.001],
            "cluster": [0, 0, 1],
            "start": [0.9, 1.9, 2.9],
            "stop": [1.1, 2.1, 3.1],
            "peak": [1.0, 2.0, 3.0],
            "amplitude": [2.0, 3.0, 4.0],
            "detection_channel": [4, 4, 4],
            "noise_channel": [5, 5, 5],
            "is_mahal_outlier": [False, True, True],
            "exclude_mahal_outlier": [False, True, False],
        }
    )
    lfp = xr.DataArray(
        np.zeros((1, 1, 3)),
        dims=("channel", "time", "event"),
        coords={"basepath": "session"},
        attrs={"shank": 2},
    )
    saved = []
    monkeypatch.setattr(
        cluster_GUI,
        "label_cluster_averages",
        lambda **_kwargs: labeled.copy(),
    )
    monkeypatch.setattr(
        cluster_GUI, "save_ds_epoch", lambda **kwargs: saved.append(kwargs)
    )

    result = cluster_GUI.annotate_event_clusters(
        event_metrics=labeled,
        ds=xr.Dataset({"lfp": lfp}),
        save_output=True,
    )

    assert len(saved) == 1
    np.testing.assert_array_equal(saved[0]["ds_epoch"].peaks, [1.0, 2.0, 3.0])
    np.testing.assert_array_equal(saved[0]["peak_voltage"], [2.0, 3.0, 4.0])
    np.testing.assert_array_equal(saved[0]["eventIDlabels"], [0, 0, 1])
    np.testing.assert_array_equal(saved[0]["flagged"], [[2.0]])
    pd.testing.assert_frame_equal(
        saved[0]["sink_features"], labeled[list(cluster_GUI.DS_SINK_FEATURES)]
    )
    assert result.equals(labeled)


def test_annotate_event_clusters_keeps_fully_flagged_label(monkeypatch):
    labeled = pd.DataFrame(
        {
            "DS_label": ["DS1"],
            "cluster": [0],
            "start": [0.9],
            "stop": [1.1],
            "peak": [1.0],
            "amplitude": [2.0],
            "detection_channel": [4],
            "noise_channel": [5],
            "is_mahal_outlier": [True],
            "exclude_mahal_outlier": [True],
        }
    )
    lfp = xr.DataArray(
        np.zeros((1, 1, 1)),
        dims=("channel", "time", "event"),
        coords={"basepath": "session"},
        attrs={"shank": 2},
    )
    saved = []
    monkeypatch.setattr(
        cluster_GUI, "label_cluster_averages", lambda **_kwargs: labeled.copy()
    )
    monkeypatch.setattr(
        cluster_GUI, "save_ds_epoch", lambda **kwargs: saved.append(kwargs)
    )

    cluster_GUI.annotate_event_clusters(
        event_metrics=labeled,
        ds=xr.Dataset({"lfp": lfp}),
    )

    assert len(saved) == 1
    np.testing.assert_array_equal(saved[0]["ds_epoch"].peaks, [1.0])
    np.testing.assert_array_equal(saved[0]["flagged"], [[1.0]])


def test_apply_labels_closes_open_outlier_viewers(monkeypatch):
    from PySide6.QtWidgets import QApplication, QDialog, QPushButton

    _app = QApplication.instance() or QApplication([])
    metrics = pd.DataFrame({"DS_label": [0, 0], "is_mahal_outlier": [False, True]})
    plotted_methods = []
    monkeypatch.setattr(
        cluster_GUI, "_resolve_session_basepath", lambda *_args: "session"
    )
    monkeypatch.setattr(
        cluster_GUI,
        "_load_hilar_cluster_averages",
        lambda **_kwargs: ({0: object()}, pd.DataFrame(), {0: 1}),
    )

    def fake_plot(**kwargs):
        plotted_methods.append(kwargs["method"])
        return cluster_GUI.plt.subplots()

    monkeypatch.setattr(
        cluster_GUI,
        "plot_cluster_csd_by_shank",
        fake_plot,
    )

    def drive_dialog(dialog):
        assert dialog.windowTitle() == "Cluster Labeling"
        buttons = dialog.findChildren(QPushButton)
        next(
            button for button in buttons if button.text() == "View Cluster Outliers"
        ).click()
        viewer = next(
            child
            for child in dialog.findChildren(QDialog)
            if child.windowTitle() == "Cluster Outliers"
        )
        assert viewer.isVisible()
        next(button for button in buttons if button.text() == "Apply Labels").click()
        assert not viewer.isVisible()
        assert not dialog.isVisible()
        return 0

    monkeypatch.setattr(cluster_GUI.QDialog, "exec", drive_dialog)
    labeled = cluster_GUI.label_cluster_averages(
        event_metrics=metrics,
    )

    assert plotted_methods == ["KCSD1D", "KCSD1D"]
    assert labeled["DS_label"].tolist() == ["DS1", "DS1"]
    assert labeled["exclude_mahal_outlier"].tolist() == [False, True]


def test_save_ds_epoch_preserves_existing_backup_when_overwriting(tmp_path):
    session = tmp_path / "session"
    session.mkdir()
    current = session / "session.DS2.events.mat"
    backup = session / "session.DS2_original.events.mat"
    current.write_bytes(b"previous current file")
    backup.write_bytes(b"original backup")
    epoch = SimpleNamespace(
        data=np.array([[0.9, 1.1]]),
        peaks=np.array([1.0]),
        durations=np.array([0.2]),
    )

    with pytest.warns(UserWarning, match="Backup already exists"):
        cluster_GUI.save_ds_epoch(
            ds_epoch=epoch,
            detection_channel=4,
            noise_channel=5,
            shank=2,
            basepath=str(session),
            event_type="DS2",
            peak_voltage=np.array([3.0]),
            eventIDlabels=np.array([1]),
            overwrite=True,
        )

    assert backup.read_bytes() == b"original backup"
    saved = loadmat(current, squeeze_me=True)
    assert saved["DS2"]["peaks"].item() == pytest.approx(1.0)


@pytest.mark.parametrize("flags", [[1, 2], [[1, 2]], [[1], [2]], [], [1]])
def test_save_ds_epoch_always_writes_flags_as_column(tmp_path, flags):
    epoch = SimpleNamespace(
        data=np.array([[0.9, 1.1], [1.9, 2.1]]),
        peaks=np.array([1.0, 2.0]),
        durations=np.array([0.2, 0.2]),
    )
    cluster_GUI.save_ds_epoch(
        ds_epoch=epoch,
        detection_channel=4,
        noise_channel=5,
        shank=2,
        basepath=str(tmp_path),
        event_type="DS2",
        peak_voltage=np.array([3.0, 4.0]),
        eventIDlabels=np.array([1, 1]),
        flagged=flags,
    )
    saved = loadmat(tmp_path / f"{tmp_path.name}.DS2.events.mat")
    actual = saved["DS2"]["flagged"][0, 0]
    assert actual.shape == (np.asarray(flags).size, 1)
    np.testing.assert_array_equal(actual[:, 0], np.asarray(flags).reshape(-1))


def test_session_basepath_can_come_from_dataset_without_reading_lfp_values():
    lfp = SimpleNamespace(coords={"basepath": SimpleNamespace(item=lambda: "session")})
    dataset = {"lfp": lfp}

    assert cluster_GUI._resolve_session_basepath(pd.DataFrame(), dataset) == "session"


@pytest.mark.parametrize("selection", ["DS1", "DS2"])
def test_fixed_cluster_labels_ignore_write_in_text(selection):
    assert cluster_GUI._resolve_cluster_label(selection, "unused") == selection


def test_write_in_cluster_label_is_trimmed():
    assert cluster_GUI._resolve_cluster_label("Write-in", "  Artifact  ") == "Artifact"


def test_write_in_cluster_label_cannot_be_empty():
    with pytest.raises(ValueError, match="label is required"):
        cluster_GUI._resolve_cluster_label("Write-in", "   ")
