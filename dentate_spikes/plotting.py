from pathlib import Path

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import neuro_py as npy
import numpy as np
import pandas as pd
from neuro_py.plotting.figure_helpers import set_plotting_defaults, set_size


def plot_csd_by_shank(
    basepath,
    avg_signal,
    shank_layout,
    method="StandardCSD",
    scale_factor=0.5,
    cmap="RdBu_r",
    figsize=None,
    dpi=200,
    get_csd_kwargs=None,
    ax=None,
):
    """Plot an average CSD heatmap and LFP traces for each probe shank.

    Parameters
    ----------
    basepath : str or pathlib.Path
        Session path passed to :func:`neuro_py.lfp.get_csd`.
    avg_signal : pandas.DataFrame
        Event-averaged LFP with time in seconds as the index and zero-based
        physical channel identifiers as columns. Shape is
        ``(n_timepoints, n_channels)``.
    shank_layout : pandas.DataFrame
        Probe layout containing ``shank``, ``channels``, and ``y`` columns.
    method : str, default "StandardCSD"
        CSD method passed to :func:`neuro_py.lfp.get_csd`.
    scale_factor : float, default 0.5
        LFP trace amplitude scale relative to the smallest channel spacing.
    cmap : str, default "RdBu_r"
        CSD heatmap colormap.
    figsize : tuple, optional
        Figure size used only when ``ax`` is not supplied.
    dpi : int, default 200
        Figure resolution used only when ``ax`` is not supplied.
    get_csd_kwargs : dict, optional
        Additional arguments for :func:`neuro_py.lfp.get_csd`.
    ax : matplotlib.axes.Axes or array-like, optional
        Existing axes, one for each shank.

    Returns
    -------
    matplotlib.figure.Figure
        Figure containing the CSD plot.
    numpy.ndarray
        One-dimensional array of shank axes.
    """
    get_csd_kwargs = {} if get_csd_kwargs is None else get_csd_kwargs
    required_layout_columns = {"shank", "channels", "y"}
    missing_columns = required_layout_columns.difference(shank_layout.columns)
    if missing_columns:
        raise ValueError(f"shank_layout is missing columns: {sorted(missing_columns)}")
    if shank_layout.empty:
        raise ValueError("shank_layout must contain at least one channel.")

    n_shanks = shank_layout["shank"].nunique()
    if ax is None:
        if figsize is None:
            figsize = set_size("nature_double")
        fig, ax = plt.subplots(1, n_shanks, figsize=figsize, dpi=dpi)
        fig.subplots_adjust(wspace=0.05)
    else:
        ax = np.atleast_1d(ax).ravel()
        if ax.size != n_shanks:
            raise ValueError(f"Expected {n_shanks} axes, got {ax.size}.")
        fig = ax[0].figure
        if any(axis.figure is not fig for axis in ax):
            raise ValueError("All axes must belong to the same figure.")
    ax = np.atleast_1d(ax).ravel()

    all_channels = shank_layout["channels"].astype(int).to_list()
    missing_signal_channels = set(all_channels).difference(avg_signal.columns)
    if missing_signal_channels:
        raise ValueError(
            f"avg_signal is missing probe channels: {sorted(missing_signal_channels)}"
        )
    global_max_amp = avg_signal.loc[:, all_channels].abs().to_numpy().max()

    shank_spacings = []
    for _, rows in shank_layout.groupby("shank", sort=False):
        raw_y = rows["y"].to_numpy(dtype=float)
        if not np.isfinite(raw_y).all():
            raise ValueError("Probe y coordinates must be finite.")
        spacings = np.diff(np.sort(raw_y))
        shank_spacings.extend(spacings[spacings > 0])
    if not shank_spacings:
        raise ValueError("Probe layout needs at least two distinct channel depths.")
    if not np.isfinite(global_max_amp) or global_max_amp <= 0:
        raise ValueError("Average LFP must contain a finite non-zero signal.")
    if not np.isfinite(scale_factor) or scale_factor <= 0:
        raise ValueError("scale_factor must be positive and finite.")
    trace_scale = min(shank_spacings) / (global_max_amp * scale_factor)

    norm = mcolors.CenteredNorm()
    image = None
    for index, shank in enumerate(shank_layout["shank"].unique()):
        shank_df = shank_layout.loc[shank_layout["shank"] == shank].copy()
        # Avoid abs(y): it aliases sites at symmetric positive/negative y.
        shank_df["depth_um"] = shank_df["y"].max() - shank_df["y"]
        shank_df = shank_df.sort_values("depth_um", kind="stable")

        channels = shank_df["channels"].astype(int).to_list()
        coords_mm = shank_df["depth_um"].to_numpy(dtype=float) / 1000.0
        if not np.all(np.diff(coords_mm) > 0):
            duplicate_depths = (
                shank_df.loc[shank_df["depth_um"].duplicated(keep=False), "depth_um"]
                .unique()
                .tolist()
            )
            raise ValueError(
                f"Shank {shank} has duplicate relative depths: "
                f"{duplicate_depths}. A 1-D CSD requires unique y coordinates."
            )

        mean_csd = npy.lfp.get_csd(
            str(basepath),
            avg_signal.loc[:, channels].to_numpy().T,
            shank=shank,
            method=method,
            coords=coords_mm,
            **get_csd_kwargs,
        )
        plot_csd = mean_csd.copy()
        if method == "StandardCSD":
            plot_csd[[0, -1]] = np.nan

        plot_coords = -shank_df["depth_um"].to_numpy(dtype=float)
        image = ax[index].pcolormesh(
            avg_signal.index,
            plot_coords,
            plot_csd,
            cmap=cmap,
            norm=norm,
            shading="nearest",
        )
        ax[index].plot(
            avg_signal.index,
            avg_signal.loc[:, channels] * trace_scale + plot_coords,
            color="k",
            linewidth=0.6,
        )
        ax[index].set_xlabel("time (s)")
        ax[index].set_yticks([])
        ax[index].spines["left"].set_visible(False)
        spacing = np.min(np.diff(np.sort(plot_coords)))
        ax[index].set_ylim(
            plot_coords.min() - spacing / 2,
            plot_coords.max() + spacing / 2,
        )

    ax[0].set_ylabel("depth (μm)")
    fig.colorbar(
        image,
        ax=ax[-1],
        label="CSD (a.u.)",
        shrink=0.5,
        location="bottom",
    )
    return fig, ax


def plot_cluster_csd_by_shank(
    basepath,
    cluster_averages,
    shank_layout,
    cluster_counts=None,
    method="StandardCSD",
    scale_factor=0.5,
    cmap="RdBu_r",
    figsize=None,
    dpi=200,
    get_csd_kwargs=None,
):
    """Plot one hilar-shank CSD/LFP column for each event cluster.

    Parameters
    ----------
    basepath : str or pathlib.Path
        CellExplorer-style session directory.
    cluster_averages : mapping
        Mapping from cluster identity to an averaged LFP DataFrame with shape
        ``(n_timepoints, n_channels)``.
    shank_layout : pandas.DataFrame
        Layout for the single selected shank.
    cluster_counts : mapping, optional
        Number of retained events in each cluster.
    method, scale_factor, cmap, get_csd_kwargs
        Passed to :func:`plot_csd_by_shank`.
    figsize : tuple, optional
        Overall figure size. The default preserves the original cluster-CSD
        paper ratio while placing clusters in columns.
    dpi : int, default 200
        Figure resolution.

    Returns
    -------
    matplotlib.figure.Figure
        Figure containing all cluster panels.
    numpy.ndarray
        One-dimensional array of cluster axes.
    """
    if not cluster_averages:
        raise ValueError("cluster_averages must contain at least one cluster.")
    shanks = shank_layout["shank"].unique()
    if len(shanks) != 1:
        raise ValueError(
            f"Expected one selected shank, found {len(shanks)}: {shanks.tolist()}."
        )

    set_plotting_defaults()
    clusters = list(cluster_averages)
    n_clusters = len(clusters)
    if figsize is None:
        figsize = set_size(
            "paper",
            fraction=1.5,
            subplots=(n_clusters + 0.5, n_clusters),
        )
    fig, axs = plt.subplots(
        1,
        n_clusters,
        figsize=figsize,
        dpi=dpi,
        squeeze=False,
        sharex=True,
        sharey=True,
    )
    fig.subplots_adjust(wspace=0.12)

    counts = {} if cluster_counts is None else cluster_counts
    for column, cluster in enumerate(clusters):
        plot_csd_by_shank(
            basepath=basepath,
            avg_signal=cluster_averages[cluster],
            shank_layout=shank_layout,
            method=method,
            scale_factor=scale_factor,
            cmap=cmap,
            get_csd_kwargs=get_csd_kwargs,
            ax=axs[:, column],
        )
        count_text = f" (n={counts[cluster]})" if cluster in counts else ""
        axs[0, column].set_title(f"Cluster {cluster}{count_text}\nShank {shanks[0]}")
        if column > 0:
            axs[0, column].set_ylabel("")

    fig.suptitle(Path(basepath).name, y=1.01)
    return fig, axs.ravel()


def plot_cluster_csd_with_lfp(
    event_metrics,
    event_mat,
    csd_all,
    coords,
    lags,
    brain_region,
    exclude_outliers: bool = True,
):
    """
    Plot cluster-averaged CSD heatmaps with overlaid LFP traces.

    All cluster panels use the same CSD color scale. A dedicated anatomical
    layer-label axis and colorbar axis are placed to the right of the cluster
    panels using GridSpec, ensuring that all axes have the same height.

    Parameters
    ----------
    event_metrics : pd.DataFrame
        DataFrame containing the ``DS_label`` cluster assignment for each event.
    event_mat : np.ndarray
        LFP data with shape ``(channel, time, event)``.
    csd_all : np.ndarray
        CSD data with shape ``(grid_point, time, event)``.
    coords : np.ndarray
        Physical channel depths in microns.
    lags : np.ndarray
        Time lags corresponding to the CSD/LFP time axis.
    brain_region : array-like
        Brain-region identity associated with each channel.
    exclude_outliers : bool, optional
        Whether to exclude outliers from the plot, by default False, else excludes using 'is_mahal_outlier'

    Returns
    -------
    fig : matplotlib.figure.Figure
        Figure object containing the plot.

    dependencies
    ------------
    numpy, matplotlib.pyplot, matplotlib.cm

    Laura Berkowitz Shuwen Ding, 2026
    """

    set_plotting_defaults()

    if exclude_outliers:
        outlier_mask = ~event_metrics["is_mahal_outlier"]
        event_metrics = event_metrics.loc[outlier_mask, :]
        event_mat = event_mat[:, :, outlier_mask]
        csd_all = csd_all[:, :, outlier_mask]

    labels = event_metrics["DS_label"].to_numpy()
    clusters = np.sort(np.unique(labels))
    n_clusters = len(clusters)

    lfp_all = event_mat
    coords = np.asarray(coords).squeeze()
    lags = np.asarray(lags).squeeze()

    # Shared CSD color limits across clusters
    cluster_csd_means = {
        clust: np.mean(csd_all[:, :, labels == clust], axis=2) for clust in clusters
    }

    vmin = min(csd_mean.min() for csd_mean in cluster_csd_means.values())
    vmax = max(csd_mean.max() for csd_mean in cluster_csd_means.values())

    n_grid, n_time = csd_all.shape[:2]
    x_pixels = np.arange(n_time)

    depth_min = coords.min()
    depth_max = coords.max()

    grid_depths = np.linspace(depth_min, depth_max, n_grid)

    if n_grid > 1:
        depth_step = grid_depths[1] - grid_depths[0]
    else:
        depth_step = 1

    depth_top = depth_min - depth_step / 2
    depth_bottom = depth_max + depth_step / 2

    extent = [
        x_pixels[0],
        x_pixels[-1],
        depth_bottom,
        depth_top,
    ]

    ytick_pos, ytick_labels = make_region_yticks(
        brain_region,
        coords,
        grid_depths,
    )

    ytick_pos = np.asarray(ytick_pos, dtype=float)
    ytick_labels = np.asarray(ytick_labels)

    fig = plt.figure(
        figsize=set_size(
            "paper",
            fraction=1.5,
            subplots=(n_clusters + 0.5, n_clusters),
        ),
        layout="constrained",
    )

    gs = fig.add_gridspec(
        nrows=1,
        ncols=n_clusters + 2,
        width_ratios=[1] * n_clusters + [0.22, 0.07],
        wspace=0.08,
    )

    axs = np.array([fig.add_subplot(gs[0, i]) for i in range(n_clusters)])

    label_ax = fig.add_subplot(gs[0, n_clusters])
    cax = fig.add_subplot(gs[0, n_clusters + 1])

    for i, clust in enumerate(clusters):
        cluster_mask = labels == clust
        csd_slice_plot = cluster_csd_means[clust]

        lfp_avg = np.mean(
            lfp_all[:, :, cluster_mask],
            axis=2,
        )

        lfp_centered = lfp_avg - lfp_avg.mean(
            axis=0,
            keepdims=True,
        )

        scale = np.std(lfp_centered) * 0.04

        # Avoid division by zero for completely flat signals.
        if scale == 0:
            scale = 1

        im1 = axs[i].imshow(
            csd_slice_plot,
            aspect="auto",
            cmap="jet",
            origin="upper",
            interpolation="nearest",
            extent=extent,
            vmin=vmin,
            vmax=vmax,
        )

        # Anatomical boundaries across each CSD panel.
        for y_pos in ytick_pos:
            axs[i].axhline(
                y_pos,
                color="k",
                linewidth=1,
                linestyle="--",
            )

        axs[i].set_ylim(depth_bottom, depth_top)
        axs[i].set_xticks([])

        if i == 0:
            axs[i].set_ylabel("Relative depth (µm)")
        else:
            axs[i].set_ylabel("")
            axs[i].tick_params(
                axis="y",
                labelleft=False,
            )

        # Axis used for plotting the LFP traces in physical depth units.
        ax_lfp = axs[i].twinx()
        ax_lfp.set_ylim(axs[i].get_ylim())
        ax_lfp.set_yticks([])
        ax_lfp.set_xticks([])

        for channel_idx in range(lfp_centered.shape[0]):
            depth = coords[channel_idx]
            lfp = lfp_centered[channel_idx, :]

            ax_lfp.plot(
                x_pixels,
                (-lfp / scale) + depth,
                color="k",
                linewidth=1,
                alpha=0.75,
            )

        # Separate x-axis displaying time rather than image-column number.
        ax_lag = axs[i].twiny()
        ax_lag.set_xlim(lags[0], lags[-1])
        ax_lag.xaxis.set_ticks_position("bottom")
        ax_lag.xaxis.set_label_position("bottom")
        ax_lag.spines["bottom"].set_position(("outward", 0))
        ax_lag.spines["top"].set_visible(False)
        ax_lag.set_xlabel("Time from peak (s)")

        n_events = cluster_mask.sum()
        axs[i].set_title(f"Cluster {clust} (N: {n_events})")

    # Assumes ytick_pos contains the end position of each layer.
    # The first layer begins at the upper edge of the plotted depth range.
    layer_ends = ytick_pos
    layer_starts = np.r_[depth_top, layer_ends[:-1]]

    layer_thickness = layer_ends - layer_starts
    layer_centers = layer_starts + layer_thickness / 2

    label_ax.set_ylim(axs[0].get_ylim())
    label_ax.set_xlim(0, 1)
    label_ax.set_xticks([])
    label_ax.set_yticks([])
    label_ax.set_frame_on(False)

    for center, label in zip(layer_centers, ytick_labels):
        label_ax.text(
            0.5,
            center,
            str(label),
            ha="center",
            va="center",
            fontsize=9,
        )

    # Optional short boundary markers beside the layer labels.
    for boundary in layer_ends:
        label_ax.hlines(
            boundary, xmin=-0.2, xmax=1.2, color="k", linewidth=0.5, linestyle="-"
        )

    cbar = fig.colorbar(
        im1,
        cax=cax,
    )
    cbar.set_label("CSD (a.u.)")

    return fig, axs


def make_region_yticks(brain_regions, coords, depth_axis):
    """
    Compute ytick positions and labels for anatomical regions.

    Parameters
    ----------
    brain_regions : array-like
        Region label for each recorded channel.
    coords : array-like
        Channel depths (µm), same length as brain_regions.
    depth_axis : array-like
        Depth axis used for plotting (e.g. length-101 interpolated axis).

    Returns
    -------
    ytick_pos : np.ndarray
        Values from depth_axis where ticks should be placed.
    ytick_labels : list[str]
        Region names corresponding to each tick.
    """

    brain_regions = np.asarray(brain_regions)
    coords = np.asarray(coords)
    depth_axis = np.asarray(depth_axis)

    # sort from superficial -> deep
    df = (
        pd.DataFrame({"coord": coords, "region": brain_regions})
        .sort_values("coord")
        .reset_index(drop=True)
    )

    # identify contiguous region blocks
    df["block"] = (df["region"] != df["region"].shift()).cumsum()

    blocks = df.groupby(["block", "region"], as_index=False).agg(
        center=("coord", "max")  # get the start of each block
    )

    # map each block center to nearest plotting depth
    ytick_pos = np.array(
        [depth_axis[np.argmin(np.abs(depth_axis - c))] for c in blocks["center"]]
    )

    ytick_labels = blocks["region"].tolist()

    return ytick_pos, ytick_labels
