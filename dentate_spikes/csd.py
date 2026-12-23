# Preserve the established public import path used by detectors and notebooks.
# ruff: noqa: N999

import pickle
from pathlib import Path

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import nelpy as nel
import neuro_py as npy

# CSD
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from kcsd import KCSD1D


def compute_event_csd(
    event_mat: np.ndarray,
    coords: np.ndarray,
    h: float = 30,
    sigma: float = 1.0,
    n_src_init: float | None = None,
    perform_cross_validation: bool = True,
    *,
    reuse_kernel: bool = False,
) -> np.ndarray:
    """
    Compute 1D Current Source Density (CSD) for each event using KCSD.

    Hyperparameters (R and lambda) are estimated once from the average event
    via cross-validation and then applied to all individual trials.

    Parameters
    ----------
    event_mat : numpy array, shape (n_channels, n_timepoints, n_events)
        Local field potential data segmented into events.
    coords : numpy array, shape (n_channels, 1)
        Electrode positions along the 1D axis in micrometers.
    h : float
        Cylindrical slice thickness in micrometers.
    sigma : float
        Tissue conductivity in S/m.
    n_src_init : float, optional
        Initial number of basis sources. Defaults to 1500 or ``n_channels * 4`` if not provided.
    perform_cross_validation : bool
        If True, optimal R and lambda are selected via cross-validation on the
        average event. If False, defaults of ``R = max electrode spacing`` and
        ``lambda = 1e-6`` are used.
    reuse_kernel : bool, optional
        Reuse one spatial kernel and apply its linear CSD operator to all events.
        Cross-validation and estimation settings remain the same. The default
        retains the existing per-event fitting path.

    Returns
    -------
    numpy.ndarray
        CSD with shape (n_grid_points, n_timepoints, n_events).

    Notes
    -----
    The following parameter is hardcoded:
        - src_type='gauss' : Gaussian basis functions

    R and lambda are selected via cross-validation on the average event when
    ``perform_cross_validation=True``.
    See cross_validation() for details on the search procedure.
    """

    if n_src_init is None:
        n_src_init = coords.shape[0] * 4

    if h is None:
        h = np.diff(coords[:, 0]).min()

    if perform_cross_validation:
        # Find the best parameters for KCSD using the average event across all events
        best_R, best_lambda = cross_validation(event_mat, coords, h, sigma, n_src_init)
        # best_R = 69.0
        # print(f"Best R: {best_R}, lambda: {best_lambda}")
    else:
        best_lambda = 1e-6  # Default value if cross-validation is not performed
        best_R = np.diff(coords[:, 0]).max()  # channel spacing as default R

    if reuse_kernel:
        # For fixed geometry/R/lambda, KCSD is linear in the measured potentials.
        # Asking the native estimator for unit-input responses produces that
        # operator without reimplementing the kernel or its regularization.
        k = do_kcsd1d(
            coords,
            np.eye(event_mat.shape[0]),
            R_init=best_R,
            lambd=best_lambda,
            h=h,
            sigma=sigma,
            n_src_init=n_src_init,
        )
        operator = k.values("CSD")
        csd_all = np.empty(
            (operator.shape[0], event_mat.shape[1], event_mat.shape[2]), dtype=float
        )
        # Bounded event blocks avoid a full-size intermediate matrix product.
        for start in range(0, event_mat.shape[2], 256):
            stop = min(start + 256, event_mat.shape[2])
            block = event_mat[:, :, start:stop]
            csd_all[:, :, start:stop] = (
                operator @ block.reshape(block.shape[0], -1)
            ).reshape(operator.shape[0], block.shape[1], block.shape[2])
        return csd_all

    # Parallelize event processing across all available cores
    csd_list = Parallel(n_jobs=-1)(
        delayed(_fit_single_event_kcsd)(
            ev, best_R, best_lambda, coords, event_mat, h, sigma, n_src_init
        )
        for ev in range(event_mat.shape[2])
    )

    # Stack results into final 3D array of shape (n_channels, n_timepoints, n_events)
    csd_all = np.stack(csd_list, axis=2)

    return csd_all


def do_kcsd1d(
    ele_pos: np.ndarray,
    pots: np.ndarray,
    lambd: float,
    h: float = 30,
    sigma: float = 1,
    n_src_init: float = 300,
    R_init: float = 120,  # for coords in um
) -> KCSD1D:
    """Fit a 1D Kernel Current Source Density (KCSD) model to electrode data.

    Parameters
    ----------
    ele_pos : numpy array, shape (n_channels, 1)
        Positions of electrodes along the 1D axis in micrometers.
    pots : numpy array, shape (n_channels, n_timepoints)
        Potentials measured by each electrode at each timepoint in millivolts.
    R_init : float
        Radius of the Gaussian basis functions, typically obtained from
        cross-validation.
    lambd : float
        Regularization parameter for ridge regression, typically obtained
        from cross-validation.
    h : float
        Thickness of the analyzed cylindrical slice in micrometers.
    sigma : float
        Electrical conductivity of the tissue in S/m.
    n_src_init : float
        Initial number of basis sources for the KCSD model.

    Returns
    -------
    k : KCSD1D object
        Fitted KCSD1D instance. Access CSD estimates via k.values('CSD')
        and the estimation space via k.estm_x.

    Notes
    -----
    The estimation space is bounded by the minimum and maximum electrode
    positions with no extension (ext_x=0). Best R and lambda should be
    obtained from cross_validation() prior to calling this function.
    """
    k = KCSD1D(
        ele_pos,
        pots,
        h=h,
        sigma=sigma,
        src_type="gauss",
        n_src_init=n_src_init,
        R_init=R_init,
        lambd=lambd,
    )
    return k


def plot_average_trace(event_df: pd.DataFrame, offset: int = 2000, ax=None):

    time_lags = event_df.index.values
    signals = event_df.values

    offsets = np.arange(signals.shape[1])[::-1] * offset

    signals_offset = signals + offsets

    if ax is None:
        _fig, ax = plt.subplots(figsize=(5, 10))

    ax.plot(time_lags, signals_offset, alpha=0.75)


def normalize_events(event_mat: np.ndarray) -> np.ndarray:
    """
    Rescales each event to the range [1, 2] based on its global min/max across
    all channels and time bins.

    Preserves the spatial and temporal shape of each event while removing
    amplitude differences between events.

    Effect on CSD-based PCA
    -----------------------
    CSD is the second spatial derivative of LFP. Because this normalization is
    a per-event global linear transform — V_norm = (V - V_min) / (V_max - V_min) + 1 —
    the spatial gradients between channels are preserved for each event. The
    resulting CSD will have the same source/sink pattern but with per-event
    amplitude equalized. PCA of these CSDs will therefore capture waveform
    shape differences (i.e. DS1 vs DS2 polarity patterns) rather than
    amplitude-driven variance. High-amplitude events such as IEDs will no
    longer dominate the first PC.

    Parameters
    ----------
    event_mat : np.ndarray, shape (n_time, n_channels, n_events)

    Returns
    -------
    np.ndarray, shape (n_time, n_channels, n_events), values in [1, 2]
    """
    n_time, n_chan, n_events = event_mat.shape

    # Collapse time × channel into a single axis for per-event min/max
    flat = event_mat.reshape(-1, n_events)  # (n_time*n_chan, n_events)
    e_min = flat.min(axis=0)  # (n_events,)
    e_max = flat.max(axis=0)  # (n_events,)

    scale = e_max - e_min
    scale[scale == 0] = 1  # guard against flat events

    normalized = (flat - e_min) / scale + 1  # maps to [1, 2]

    return normalized.reshape(n_time, n_chan, n_events)


def cross_validation(
    event_mat: np.ndarray,
    coords: np.ndarray,
    h: float = 200,
    sigma: float = 0.3,
    n_src_init: float = 300,
    R_init: float = 120,  # for coords in um
    suggest_lambda: bool = True,
) -> tuple[float, float]:
    """
    Perform KCSD1D cross-validation to determine optimal source width and
    regularization parameters.

    This function computes the average event across all events, initializes
    a 1D Kernel Current Source Density (KCSD) model, and performs
    cross-validation over a range of source radii (`R`) and regularization
    parameters (`lambda`). The optimal values selected by KCSD are returned.

    Parameters
    ----------
    event_mat : ndarray of shape (n_channels, n_timepoints, n_events)
        Event-aligned LFP data. The mean across the event dimension is used
        as the input potential matrix for KCSD estimation.
    coords : ndarray of shape (n_channels, 1)
        Electrode coordinates corresponding to the channels in `event_mat`.
        Passed to KCSD1D as the electrode locations.
    h : float
        Assumed vertical extent (thickness) of the current sources.
    sigma : float
        Tissue conductivity (S/m) used in the forward model.
    n_src_init : float
        Initial number of basis sources for the KCSD model.
    suggest_lambda : bool
        If True, use ``KCSD1D.suggest_lambda()`` to generate the lambda search
        space. If False, uses ``np.logspace(-8, -5, 50)``.

    Returns
    -------
    best_R : float
        Optimal source radius selected by cross-validation.

    best_lambda : float
        Optimal regularization parameter selected by cross-validation.

    Notes
    -----
    The cross-validation search space is defined as:

    - `Rs`: 10 evenly spaced values between half the minimum electrode
      spacing and 4 times the minimum electrode spacing.
    - `lambdas`: values returned by ``KCSD1D.suggest_lambda()``.

    The function uses the mean event waveform across all events and does
    not perform cross-validation separately for individual events.

    Examples
    --------
    >>> best_R, best_lambda = cross_validation(
    ...     event_mat,
    ...     ele_pos,
    ...     n_src_init=1500,
    ...     h=50,
    ...     sigma=1.0,
    ... )
    >>> print(best_R, best_lambda)
    """
    avg_event = np.mean(event_mat, axis=2)
    xmin = coords[:, 0].min()
    xmax = coords[:, 0].max()

    k = KCSD1D(
        coords,
        avg_event,
        h=h,
        sigma=sigma,
        xmin=xmin,
        xmax=xmax,
        src_type="gauss",
        n_src_init=n_src_init,
        R_init=R_init,
    )

    if suggest_lambda:
        lambdas = k.suggest_lambda()
    else:
        lambdas = np.logspace(-8, -5, 50)

    best_R, best_lambda = k.cross_validate(lambdas=lambdas)

    return best_R, best_lambda


def _fit_single_event_kcsd(
    ev, best_R, best_lambda, coords, event_mat, h, sigma, n_src_init
):
    """Helper for parallel KCSD fitting."""
    k = do_kcsd1d(
        coords,
        event_mat[:, :, ev],
        R_init=best_R,
        lambd=best_lambda,
        h=h,
        sigma=sigma,
        n_src_init=n_src_init,
    )
    return k.values("CSD")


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
    """
    Plot average CSD heatmaps with overlaid LFP traces, one subplot per shank,
    aligned to real channel depth.

    Parameters
    ----------
    basepath : str
        Path passed through to npy.lfp.get_csd.
    avg_signal : pd.DataFrame
        Averaged LFP, channels as columns, time as index.
    shank_layout : pd.DataFrame
        Must contain columns: shank, channels, y (depth coordinate).
    method : str, default "StandardCSD"
        CSD method passed to npy.lfp.get_csd (e.g. "StandardCSD", "DeltaiCSD", "KCSD1D").
    scale_factor : float, default 0.5
        Controls trace amplitude scaling relative to channel spacing.
        Smaller = taller traces.
    cmap : str, default "RdBu_r"
        Diverging colormap for the CSD heatmap.
    figsize : tuple, optional
        Passed to plt.subplots. Defaults to npy.plotting.set_size("nature_double") if None.
    dpi : int, default 200
        Figure DPI.
    get_csd_kwargs : dict, optional
        Extra keyword arguments forwarded to npy.lfp.get_csd (e.g. method-specific params).
    ax : matplotlib Axes or array-like of Axes, optional
        Existing axes, one per shank in shank_layout.shank.unique() order.
        If None, create a new figure. figsize and dpi apply only to new figures.

    Returns
    -------
    fig, ax : matplotlib Figure and array of Axes
    """
    get_csd_kwargs = get_csd_kwargs or {}
    n_shanks = shank_layout.shank.nunique()
    if ax is None:
        if figsize is None:
            figsize = npy.plotting.set_size("nature_double")
        fig, ax = plt.subplots(1, n_shanks, figsize=figsize, dpi=dpi)
        fig.subplots_adjust(wspace=0.05)
    else:
        ax = np.atleast_1d(ax).ravel()
        if ax.size != n_shanks:
            raise ValueError(f"Expected {n_shanks} axes, got {ax.size}.")
        fig = ax[0].figure
        if any(a.figure is not fig for a in ax):
            raise ValueError("All axes must belong to the same figure.")

    # ensure ax is always iterable (in case of a single shank)
    ax = np.atleast_1d(ax).ravel()

    norm = mcolors.CenteredNorm()

    all_channels = shank_layout.channels.to_list()
    global_max_amp = avg_signal.loc[:, all_channels].abs().to_numpy().max()

    shank_spacings = []
    for _, rows in shank_layout.groupby("shank", sort=False):
        raw_y = rows.y.to_numpy(dtype=float)
        if not np.isfinite(raw_y).all():
            raise ValueError("Probe y coordinates must be finite.")
        spacings = np.diff(np.sort(raw_y))
        shank_spacings.extend(spacings[spacings > 0])
    if not shank_spacings:
        raise ValueError("Probe layout needs at least two distinct channel depths.")
    min_spacing = min(shank_spacings)

    trace_scale = abs(min_spacing / (global_max_amp * scale_factor))

    im = None
    for i, shank in enumerate(shank_layout.shank.unique()):
        shank_df = shank_layout.query("shank == @shank").copy()
        # CellExplorer y coordinates can span negative and positive values.
        # abs(y) aliases symmetric sites (for example, -20 and +20). Use
        # the project-wide relative-depth convention instead: shallow = 0.
        shank_df["depth_um"] = shank_df.y.max() - shank_df.y
        shank_df = shank_df.sort_values(
            "depth_um", ascending=True
        )  # required ascending for get_csd

        channels = shank_df.channels.to_list()
        coords_mm = shank_df.depth_um.to_numpy(dtype=float) / 1000.0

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
            basepath,
            avg_signal.loc[:, channels].to_numpy().T,
            shank=shank,
            method=method,
            coords=coords_mm,
            **get_csd_kwargs,
        )

        # The second derivative has no electrode outside either boundary, so
        # StandardCSD boundary estimates are not interpretable. Keep the LFP
        # traces, but mask those two heatmap rows.
        plot_csd = mean_csd.copy()
        if method == "StandardCSD":
            plot_csd[[0, -1]] = np.nan

        # negate coords only for display positioning — shallow near 0, deep more negative,
        # so shallow renders near the top with a normal (non-inverted) y-axis.
        plot_coords = -shank_df.depth_um.to_numpy(dtype=float)

        im = ax[i].pcolormesh(
            avg_signal.index,
            plot_coords,
            plot_csd,
            cmap=cmap,
            norm=norm,
            shading="nearest",
        )

        ax[i].plot(
            avg_signal.index,
            avg_signal.loc[:, channels] * trace_scale + plot_coords,
            color="k",
            linewidth=0.6,
        )

        ax[i].set_xlabel("time (s)")
        ax[i].set_yticks([])
        ax[i].spines["left"].set_visible(False)
        spacing = np.min(np.diff(np.sort(plot_coords)))
        ax[i].set_ylim(
            plot_coords.min() - spacing / 2,
            plot_coords.max() + spacing / 2,
        )

    ax[0].set_ylabel("depth (μm)")
    fig.colorbar(im, ax=ax[-1], label="CSD (a.u.)", shrink=0.5, location="bottom")

    return fig, ax


def plot_session_csd_summary(
    event_metrics,
    *,
    exclude_outliers=False,
    window=(-0.15, 0.15),
    method="KCSD1D",
    scale_factor=0.5,
    cmap="RdBu_r",
    figsize=None,
    dpi=100,
    get_csd_kwargs=None,
    source_name="event_metrics",
):
    """Return a figure of cluster averages for one session without saving it.

    Pass the event table from detection.main. Reload peri-event LFP on
    the full Hil-tagged shank, excluding Bad contacts. Each panel estimates
    CSD from its cluster's mean LFP and has an independent color scale.
    """
    window = _validate_summary_window(window)
    get_csd_kwargs = get_csd_kwargs or {}
    required_columns = {"DS_label", "peak", "basepath"}
    missing_columns = required_columns.difference(event_metrics.columns)
    if missing_columns:
        raise ValueError(
            f"{source_name} is missing event columns: {sorted(missing_columns)}"
        )

    plot_metrics = event_metrics.copy()
    if exclude_outliers:
        if "is_mahal_outlier" not in plot_metrics:
            raise ValueError(f"{source_name} has no is_mahal_outlier column.")
        plot_metrics = plot_metrics.loc[~plot_metrics["is_mahal_outlier"]]
    plot_metrics = plot_metrics.dropna(subset=["DS_label", "peak"])
    if plot_metrics.empty:
        raise ValueError(f"No events remain to plot in {source_name}.")

    basepaths = event_metrics["basepath"].dropna().astype(str).unique()
    if len(basepaths) != 1:
        raise ValueError(
            f"Expected one basepath in {source_name}, got {len(basepaths)}."
        )
    basepath = basepaths[0]

    shank_layout = npy.io.load_probe_layout(basepath).copy()
    required_layout_columns = {"shank", "channels", "y"}
    missing_layout_columns = required_layout_columns.difference(shank_layout.columns)
    if missing_layout_columns:
        raise ValueError(
            f"Probe layout for {basepath} is missing columns: "
            f"{sorted(missing_layout_columns)}"
        )

    # CellExplorer channel tags are one-based; probe-layout/LFP channel
    # identifiers are zero-based. Restrict the full probe layout to the
    # one shank containing the Hil tag, then omit explicitly bad channels.
    try:
        channel_tags = npy.io.load_channel_tags(basepath) or {}
    except (FileNotFoundError, IndexError, KeyError):
        channel_tags = {}

    hil_channels = channel_tags.get("Hil", {})
    if isinstance(hil_channels, dict):
        hil_channels = hil_channels.get("channels", [])
    if hil_channels is None:
        hil_channels = []
    hil_channels = np.asarray(hil_channels).reshape(-1)
    if hil_channels.size == 0 or not np.isfinite(hil_channels.astype(float)).all():
        raise ValueError(f"No valid Hil channel tag found for {basepath}.")
    hil_channels = hil_channels.astype(int) - 1
    shank_layout["channels"] = shank_layout["channels"].astype(int)
    hil_shanks = (
        shank_layout.loc[shank_layout["channels"].isin(hil_channels), "shank"]
        .dropna()
        .unique()
    )
    if len(hil_shanks) != 1:
        raise ValueError(
            f"Hil tag channels {hil_channels.tolist()} must map to exactly "
            f"one probe shank for {basepath}; found {hil_shanks.tolist()}."
        )
    hil_shank = hil_shanks[0]
    shank_layout = shank_layout.loc[shank_layout["shank"] == hil_shank].copy()

    bad_channels = channel_tags.get("Bad", {})
    if isinstance(bad_channels, dict):
        bad_channels = bad_channels.get("channels", [])
    if bad_channels is None:
        bad_channels = []
    bad_channels = np.asarray(bad_channels, dtype=int).reshape(-1) - 1
    shank_layout = shank_layout.loc[~shank_layout["channels"].isin(bad_channels)].copy()
    if shank_layout.empty:
        raise ValueError(f"No usable probe channels found for {basepath}.")

    channels = shank_layout["channels"].to_list()
    xml_data = npy.io.loadXML(basepath)
    if xml_data is None:
        raise FileNotFoundError(f"No XML acquisition metadata in {basepath}.")
    lfp_fs = float(xml_data[1])
    if not np.isfinite(lfp_fs) or lfp_fs <= 0:
        raise ValueError(f"Invalid LFP sampling rate for {basepath}: {lfp_fs}.")

    # Load only the union of samples needed by any retained event. Two
    # samples of padding protect the requested window from timestamp
    # rounding and interpolation at each epoch boundary.
    all_events = plot_metrics["peak"].to_numpy(dtype=float)
    sample_padding = 2.0 / lfp_fs
    load_intervals = np.column_stack(
        (
            np.maximum(0.0, all_events + window[0] - sample_padding),
            all_events + window[1] + sample_padding,
        )
    )
    load_epochs = nel.EpochArray(load_intervals).merge()
    lfp = npy.io.LFPLoader(
        basepath,
        channels=channels,
        ext="lfp",
        epoch=load_epochs,
    )
    clusters = sorted(plot_metrics["DS_label"].unique(), key=str)
    shanks = shank_layout["shank"].unique()
    n_clusters = len(clusters)
    n_shanks = len(shanks)
    if n_shanks != 1:
        raise ValueError(f"Expected one Hil shank for {basepath}, found {n_shanks}.")

    if figsize is None:
        dataset_figsize = npy.plotting.set_size(
            "paper",
            fraction=1.5,
            subplots=(n_clusters + 0.5, n_clusters),
        )
    else:
        dataset_figsize = figsize
    fig, axs = plt.subplots(
        1,
        n_clusters,
        figsize=dataset_figsize,
        dpi=dpi,
        squeeze=False,
        sharex=True,
        sharey=True,
    )
    fig.subplots_adjust(wspace=0.12)

    for col, cluster in enumerate(clusters):
        cluster_events = plot_metrics.loc[
            plot_metrics["DS_label"] == cluster, "peak"
        ].to_numpy(dtype=float)
        avg_signal = npy.process.peth(
            data=lfp,
            events=cluster_events,
            window=list(window),
        )
        avg_signal.columns = channels

        plot_csd_by_shank(
            basepath=basepath,
            avg_signal=avg_signal,
            shank_layout=shank_layout,
            method=method,
            scale_factor=scale_factor,
            cmap=cmap,
            get_csd_kwargs=get_csd_kwargs,
            ax=axs[:, col],
        )
        axs[0, col].set_title(
            f"Cluster {cluster} (n={len(cluster_events)})\nShank {shanks[0]}"
        )
        if col > 0:
            axs[0, col].set_ylabel("")

    fig.suptitle(Path(basepath).name, y=1.01)

    return fig


def _validate_summary_window(window):
    window = tuple(float(value) for value in window)
    if len(window) != 2 or window[0] >= window[1]:
        raise ValueError("window must be an increasing (start, stop) pair.")
    if window[0] > -0.1 or window[1] < 0.1:
        raise ValueError("window must include at least 100 ms on either side.")
    return window


def plot_saved_csd_summaries(
    save_path,
    output_path,
    exclude_outliers=False,
    window=(-0.1, 0.1),
    method="KCSD1D",
    scale_factor=0.5,
    cmap="RdBu_r",
    figsize=None,
    dpi=300,
    get_csd_kwargs=None,
):
    """Save one hilar-shank CSD/LFP summary per detection result.

    The saved event-aligned LFP and CSD arrays are not used. Instead, the
    function reloads every non-bad channel on the shank containing the
    CellExplorer ``Hil`` channel tag from each session basepath, restricted
    to the merged peri-event windows needed for the plot, and computes a
    fresh average around the event peaks in each cluster.
    Each cluster is plotted as one column using :func:`plot_csd_by_shank`.

    Parameters
    ----------
    save_path : str or pathlib.Path
        Folder containing ``(event_metrics, ds)`` pickle files written by
        ``detection.main``.
    output_path : str or pathlib.Path, optional
        Folder for the PNG summaries. Required.
    exclude_outliers : bool, default False
        Exclude events marked by ``is_mahal_outlier`` before averaging.
    window : pair of float, default (-0.1, 0.1)
        Peri-event window in seconds. It must include at least 100 ms on
        both sides of the event.
    method, scale_factor, cmap, get_csd_kwargs
        Passed to ``plot_csd_by_shank``.
    figsize : tuple, optional
        Overall figure size. By default it uses the original cluster-CSD
        paper ratio while retaining one cluster per column.
    dpi : int, default 300
        Saved figure resolution.

    Returns
    -------
    dict
        Mapping from each input pickle path to its saved figure path.
    """
    window = _validate_summary_window(window)

    save_path = Path(save_path)
    if not save_path.is_dir():
        raise ValueError(f"Results folder does not exist: {save_path}")

    output_path = Path(output_path)
    output_path.mkdir(parents=True, exist_ok=True)
    result_files = sorted(save_path.glob("*.pkl"))
    if not result_files:
        raise FileNotFoundError(f"No .pkl result files found in {save_path}")

    get_csd_kwargs = get_csd_kwargs or {}
    figures = {}
    for result_file in result_files:
        with result_file.open("rb") as f:
            event_metrics, _ = pickle.load(f)

        fig = plot_session_csd_summary(
            event_metrics,
            exclude_outliers=exclude_outliers,
            window=window,
            method=method,
            scale_factor=scale_factor,
            cmap=cmap,
            figsize=figsize,
            dpi=dpi,
            get_csd_kwargs=get_csd_kwargs,
            source_name=result_file.name,
        )
        figure_path = output_path / f"{result_file.stem}_csd_lfp_summary.png"
        fig.savefig(figure_path, dpi=dpi, bbox_inches="tight")
        figures[result_file] = figure_path
        plt.close(fig)
        print(f"Saved {figure_path}")

    return figures
