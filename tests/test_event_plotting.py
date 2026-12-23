import numpy as np
import pandas as pd

from dentate_spikes import plotting as event_plotting


def test_plot_csd_by_shank_orders_channels_by_monotonic_relative_depth(
    monkeypatch,
):
    average = pd.DataFrame(
        {
            10: [0.0, 1.0, 0.0],
            11: [0.0, 2.0, 0.0],
            12: [0.0, 3.0, 0.0],
        },
        index=[-0.1, 0.0, 0.1],
    )
    layout = pd.DataFrame(
        {
            "channels": [12, 10, 11],
            "shank": [2, 2, 2],
            "y": [-40.0, 40.0, 0.0],
        }
    )
    csd_call = {}

    def fake_get_csd(basepath, signal, *, shank, method, coords, **kwargs):
        csd_call.update(
            basepath=basepath,
            signal=signal,
            shank=shank,
            method=method,
            coords=coords,
            kwargs=kwargs,
        )
        return np.ones_like(signal)

    monkeypatch.setattr(event_plotting.npy.lfp, "get_csd", fake_get_csd)

    fig, axes = event_plotting.plot_csd_by_shank(
        "session",
        average,
        layout,
        method="DeltaiCSD",
    )

    assert len(axes) == 1
    assert csd_call["shank"] == 2
    np.testing.assert_allclose(csd_call["coords"], [0.0, 0.04, 0.08])
    np.testing.assert_allclose(
        csd_call["signal"],
        average.loc[:, [10, 11, 12]].to_numpy().T,
    )
    event_plotting.plt.close(fig)


def test_cluster_csd_figure_keeps_clusters_in_columns_and_original_ratio(
    monkeypatch,
):
    average = pd.DataFrame(
        np.ones((3, 2)),
        index=[-0.1, 0.0, 0.1],
        columns=[3, 4],
    )
    layout = pd.DataFrame({"channels": [3, 4], "shank": [1, 1], "y": [20.0, 0.0]})
    calls = []

    def fake_plot_csd_by_shank(**kwargs):
        calls.append(kwargs)
        return kwargs["ax"][0].figure, np.asarray(kwargs["ax"])

    monkeypatch.setattr(
        event_plotting,
        "plot_csd_by_shank",
        fake_plot_csd_by_shank,
    )

    fig, axes = event_plotting.plot_cluster_csd_by_shank(
        "session",
        {0: average, 1: average, 2: average},
        layout,
        cluster_counts={0: 5, 1: 3, 2: 2},
    )

    assert len(axes) == 3
    assert len(calls) == 3
    assert all(len(call["ax"]) == 1 for call in calls)
    expected_size = event_plotting.set_size(
        "paper",
        fraction=1.5,
        subplots=(3.5, 3),
    )
    np.testing.assert_allclose(fig.get_size_inches(), expected_size)
    assert axes[0].get_title().startswith("Cluster 0 (n=5)")
    assert axes[2].get_title().startswith("Cluster 2 (n=2)")
    event_plotting.plt.close(fig)
