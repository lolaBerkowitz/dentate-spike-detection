# IO
import os
import pickle
import warnings

# CSD
import matplotlib.pyplot as plt
import nelpy as nel
import neuro_py as npy
import numpy as np
import pandas as pd
import xarray as xr
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
)
from scipy.io import savemat

from dentate_spikes.io import DS_SINK_FEATURES
from dentate_spikes.plotting import (
    plot_cluster_csd_by_shank,
    plot_cluster_csd_with_lfp,
)


def _normalize_outlier_selection(clusters, exclude_outliers):
    """Return one outlier-exclusion decision for every original cluster."""
    clusters = list(clusters)
    if isinstance(exclude_outliers, (bool, np.bool_)):
        return {cluster: bool(exclude_outliers) for cluster in clusters}
    if not isinstance(exclude_outliers, dict):
        raise TypeError("exclude_outliers must be a bool or cluster-to-bool mapping")
    unknown = set(exclude_outliers).difference(clusters)
    if unknown:
        unknown = sorted(unknown, key=str)
        raise ValueError(f"Outlier selection contains unknown clusters: {unknown}")
    return {cluster: bool(exclude_outliers.get(cluster, False)) for cluster in clusters}


def _outlier_exclusion_mask(event_metrics, exclude_outliers):
    """Rows to omit from a summary under a global or per-cluster policy."""
    if "is_mahal_outlier" not in event_metrics:
        raise ValueError("event_metrics has no is_mahal_outlier column to exclude.")
    clusters = event_metrics["DS_label"].dropna().unique()
    selection = _normalize_outlier_selection(clusters, exclude_outliers)
    selected_cluster = (
        event_metrics["DS_label"].map(selection).fillna(False).astype(bool)
    )
    return event_metrics["is_mahal_outlier"].astype(bool) & selected_cluster


def _cluster_outlier_diagnostic_text(event_metrics, cluster):
    """Compact cluster-level outlier counts and CSD influence metrics."""
    rows = event_metrics.loc[event_metrics["DS_label"] == cluster]
    n_total = len(rows)
    default_outliers = pd.Series(False, index=rows.index)
    n_outlier = int(rows.get("is_mahal_outlier", default_outliers).sum())
    parts = [f"outliers {n_outlier}/{n_total}"]
    if n_total and "cluster_outlier_mean_shift_fraction" in rows:
        value = rows["cluster_outlier_mean_shift_fraction"].dropna()
        if not value.empty:
            parts.append(f"mean shift {100 * value.iloc[0]:.1f}%")
    if n_total and "cluster_outlier_scatter_fraction" in rows:
        value = rows["cluster_outlier_scatter_fraction"].dropna()
        if not value.empty:
            parts.append(f"scatter {100 * value.iloc[0]:.1f}%")
    if n_outlier and "csd_mean_influence" in rows:
        value = rows.loc[rows["is_mahal_outlier"], "csd_mean_influence"].dropna()
        if not value.empty:
            parts.append(f"max influence {value.max():.3g}")
    return ", ".join(parts)


def _resolve_session_basepath(
    event_metrics: pd.DataFrame,
    ds: xr.Dataset | None,
) -> str | None:
    """Resolve and cross-check the session path without reading saved LFP."""
    metrics_basepath = None
    if "basepath" in event_metrics:
        basepaths = event_metrics["basepath"].dropna().astype(str).unique()
        if len(basepaths) > 1:
            raise ValueError(
                f"Expected one event basepath, found {len(basepaths)}: "
                f"{basepaths.tolist()}."
            )
        if len(basepaths) == 1:
            metrics_basepath = basepaths[0]

    dataset_basepath = None
    if ds is not None and "lfp" in ds and "basepath" in ds["lfp"].coords:
        dataset_basepath = str(ds["lfp"].coords["basepath"].item())

    if (
        metrics_basepath is not None
        and dataset_basepath is not None
        and os.path.normcase(os.path.normpath(metrics_basepath))
        != os.path.normcase(os.path.normpath(dataset_basepath))
    ):
        raise ValueError(
            "event_metrics and ds refer to different session basepaths: "
            f"{metrics_basepath!r} != {dataset_basepath!r}."
        )
    return metrics_basepath or dataset_basepath


def _zero_based_tag_channels(channel_tags: dict, tag: str) -> np.ndarray:
    """Return a CellExplorer channel tag as zero-based physical IDs."""
    tagged_channels = channel_tags.get(tag, {})
    if isinstance(tagged_channels, dict):
        tagged_channels = tagged_channels.get("channels", [])
    if tagged_channels is None:
        tagged_channels = []

    try:
        tagged_channels = np.asarray(tagged_channels, dtype=float).reshape(-1)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Channel tag {tag!r} contains invalid channels.") from exc
    if tagged_channels.size == 0:
        return np.array([], dtype=int)
    if (
        not np.isfinite(tagged_channels).all()
        or np.any(tagged_channels < 1)
        or not np.all(tagged_channels == np.floor(tagged_channels))
    ):
        raise ValueError(
            f"Channel tag {tag!r} must contain positive one-based integers."
        )
    return tagged_channels.astype(int) - 1


def _load_hilar_cluster_averages(
    event_metrics: pd.DataFrame,
    basepath: str,
    exclude_outliers: bool | dict,
    window: tuple[float, float],
):
    """Load event-windowed Hil-shank LFP and average it by cluster.

    Parameters
    ----------
    event_metrics : pandas.DataFrame
        Event table with peak times in seconds and cluster identities in
        ``DS_label``.
    basepath : str
        CellExplorer-style session directory.
    exclude_outliers : bool or dict
        Exclude all Mahalanobis outliers or only those in clusters mapped to
        True before averaging.
    window : tuple of float
        Peri-event window in seconds. It must include at least 100 ms before
        and after each peak.
    Returns
    -------
    dict
        Cluster identity to averaged LFP DataFrame, each shaped
        ``(n_timepoints, n_channels)``.
    pandas.DataFrame
        Probe layout restricted to non-bad channels on the Hil shank.
    dict
        Cluster identity to retained event count.
    """
    window = tuple(float(value) for value in window)
    if len(window) != 2 or window[0] >= window[1]:
        raise ValueError("window must be an increasing (start, stop) pair.")
    if window[0] > -0.1 or window[1] < 0.1:
        raise ValueError("window must include at least 100 ms on either side.")

    required_columns = {"DS_label", "peak"}
    missing_columns = required_columns.difference(event_metrics.columns)
    if missing_columns:
        raise ValueError(f"event_metrics is missing columns: {sorted(missing_columns)}")
    plot_metrics = event_metrics.copy()
    if isinstance(exclude_outliers, dict) or exclude_outliers:
        plot_metrics = plot_metrics.loc[
            ~_outlier_exclusion_mask(plot_metrics, exclude_outliers)
        ]
    plot_metrics = plot_metrics.dropna(subset=["DS_label", "peak"])
    if plot_metrics.empty:
        raise ValueError("No events remain to plot after filtering.")
    event_peaks = plot_metrics["peak"].to_numpy(dtype=float)
    if not np.isfinite(event_peaks).all():
        raise ValueError("Event peak times must be finite seconds.")

    shank_layout = npy.io.load_probe_layout(basepath)
    if shank_layout is None:
        raise FileNotFoundError(f"No probe layout found for {basepath}.")
    shank_layout = shank_layout.copy()
    required_layout_columns = {"shank", "channels", "y"}
    missing_layout_columns = required_layout_columns.difference(shank_layout.columns)
    if missing_layout_columns:
        raise ValueError(
            f"Probe layout for {basepath} is missing columns: "
            f"{sorted(missing_layout_columns)}"
        )
    shank_layout["channels"] = shank_layout["channels"].astype(int)

    try:
        channel_tags = npy.io.load_channel_tags(basepath) or {}
    except (FileNotFoundError, IndexError, KeyError):
        channel_tags = {}
    hil_channels = _zero_based_tag_channels(channel_tags, "Hil")
    if hil_channels.size == 0:
        raise ValueError(f"No valid Hil channel tag found for {basepath}.")
    hil_shanks = (
        shank_layout.loc[shank_layout["channels"].isin(hil_channels), "shank"]
        .dropna()
        .unique()
    )
    if len(hil_shanks) != 1:
        raise ValueError(
            f"Hil tag channels {hil_channels.tolist()} must map to exactly one "
            f"probe shank for {basepath}; found {hil_shanks.tolist()}."
        )
    shank_layout = shank_layout.loc[shank_layout["shank"] == hil_shanks[0]].copy()

    bad_channels = _zero_based_tag_channels(channel_tags, "Bad")
    shank_layout = shank_layout.loc[~shank_layout["channels"].isin(bad_channels)].copy()
    if shank_layout.empty:
        raise ValueError(f"No usable Hil-shank channels found for {basepath}.")
    channels = shank_layout["channels"].to_list()

    xml_data = npy.io.loadXML(basepath)
    if xml_data is None:
        raise FileNotFoundError(f"No XML acquisition metadata found in {basepath}.")
    lfp_sampling_rate = float(xml_data[1])
    if not np.isfinite(lfp_sampling_rate) or lfp_sampling_rate <= 0:
        raise ValueError(
            f"Invalid LFP sampling rate for {basepath}: {lfp_sampling_rate}."
        )

    sample_padding = 2.0 / lfp_sampling_rate
    load_intervals = np.column_stack(
        (
            np.maximum(0.0, event_peaks + window[0] - sample_padding),
            event_peaks + window[1] + sample_padding,
        )
    )
    load_epochs = nel.EpochArray(load_intervals).merge()
    lfp = npy.io.LFPLoader(
        basepath=basepath,
        channels=channels,
        ext="lfp",
        epoch=load_epochs,
    )

    cluster_averages = {}
    cluster_counts = {}
    clusters = sorted(plot_metrics["DS_label"].unique(), key=str)
    for cluster in clusters:
        cluster_events = plot_metrics.loc[
            plot_metrics["DS_label"] == cluster, "peak"
        ].to_numpy(dtype=float)
        avg_signal = npy.process.peth(
            data=lfp,
            events=cluster_events,
            window=list(window),
        )
        if not isinstance(avg_signal, pd.DataFrame):
            avg_signal = pd.DataFrame(avg_signal)
        if avg_signal.shape[1] != len(channels):
            raise ValueError(
                "Peri-event average channel count does not match the loaded "
                f"Hil shank: {avg_signal.shape[1]} != {len(channels)}."
            )
        avg_signal.columns = channels
        cluster_averages[cluster] = avg_signal
        cluster_counts[cluster] = len(cluster_events)

    return cluster_averages, shank_layout, cluster_counts


def _resolve_cluster_label(selection: str, write_in_text: str) -> str:
    """Resolve a fixed or user-supplied cluster label."""
    if selection in {"DS1", "DS2"}:
        return selection
    if selection != "Write-in":
        raise ValueError(f"Unknown cluster label option: {selection!r}.")

    write_in_label = write_in_text.strip()
    if not write_in_label:
        raise ValueError("A label is required when Write-in is selected.")
    if (
        not write_in_label.isascii()
        or not write_in_label.isidentifier()
        or not write_in_label[0].isalpha()
        or len(write_in_label) > 63
    ):
        raise ValueError(
            "Use a MATLAB identifier starting with a letter (max 63 characters)."
        )
    return write_in_label


def label_cluster_averages(
    event_metrics: pd.DataFrame,
    ds: xr.Dataset | None = None,
    event_mat: np.ndarray | None = None,
    csd_all: np.ndarray | None = None,
    coords: np.ndarray | None = None,
    lags: np.ndarray | None = None,
    brain_region: np.ndarray | None = None,
    exclude_outliers: bool | dict = True,
    window: tuple[float, float] = (-0.1, 0.1),
    method: str = "KCSD1D",
    scale_factor: float = 0.5,
    cmap: str = "RdBu_r",
    get_csd_kwargs: dict | None = None,
):
    """
    Display cluster-averaged CSDs in an interactive Qt window and
    relabel clusters as DS1, DS2, or a user-supplied label.


    When a session basepath is available, this function reloads only the
    event-windowed LFP samples from non-bad channels on the shank containing
    the CellExplorer ``Hil`` tag. It computes fresh cluster averages and plots
    one full-length shank CSD/LFP panel per column. The saved event-aligned LFP
    and CSD arrays are not used. The legacy array plot remains available only
    when no session basepath can be resolved.


    After the user clicks the "Apply Labels" button, all events
    belonging to a given cluster are relabeled according to the
    selected mapping. The relabeled DataFrame is returned.


    Parameters
    ----------
    event_metrics : pandas.DataFrame
        Event-level metadata table containing a ``'DS_label'`` column.
        Prior to relabeling, this column should contain the integer
        cluster identities produced by clustering (e.g., 0, 1, 2).


    event_mat : numpy.ndarray
        LFP data with shape ``(n_channels, n_timepoints, n_events)``.


    csd_all : numpy.ndarray
        Current source density data with shape
        ``(n_gridpoints, n_timepoints, n_events)``.


    coords : numpy.ndarray
        Physical recording depths corresponding to each LFP channel,
        expressed in microns.


    lags : numpy.ndarray
        Time values corresponding to the CSD and LFP time axis.


    brain_region : array-like
        Brain-region annotation associated with each recording channel.
        Used for displaying anatomical boundaries and layer labels in
        the CSD plots.
    ds: xr.Dataset
        Xarray dataset containing the CSD, LFP, coords, lags, and brain_region (output of detection.main())
    exclude_outliers : bool or dict, default True
        Initial Mahalanobis-outlier exclusion state. A bool applies to every
        cluster; a mapping supplies the initial state by original GMM cluster.
        The user can change these decisions in the GUI before applying labels.
    method : str, default "KCSD1D"
        CSD estimator used for the basepath-based cluster summary and outlier
        viewer plots. Passed to ``neuro_py.lfp.get_csd``.
    window : tuple of float, default (-0.1, 0.1)
        Peri-event window in seconds. It must include at least 100 ms before
        and after each event peak.


    Returns
    -------
    pandas.DataFrame
        Copy of ``event_metrics`` with the ``'DS_label'`` column
        replaced by the user-assigned labels and ``exclude_mahal_outlier``
        marking outliers to flag when event files are saved:


        - ``'DS1'``
        - ``'DS2'``
        - a non-empty write-in label


    Notes
    -----
    The original ``event_metrics`` object is not modified. A copy is
    created internally and returned after relabeling.


    The function opens a standalone Qt dialog containing both the
    cluster-average CSD figure and the cluster-label selection widgets.
    Changing the outlier selection does not recompute the summary figure.


    Examples
    --------
    >>> event_metrics_labeled = label_cluster_averages(
    ...    event_metrics=event_metrics,
    ...    event_mat=event_mat,
    ...    csd_all=csd_all,
    ...    coords=coords,
    ...    lags=lags,
    ...    brain_region=brain_region,
    ... )


    If the original clustering produced:


    >>> event_metrics["DS_label"].unique()
    array([0, 1, 2])


    and the user selects:


    - Cluster 0 -> DS1
    - Cluster 1 -> Write-in: Artifact
    - Cluster 2 -> DS2


    then the returned DataFrame will contain:


    >>> event_metrics_labeled["DS_label"].unique()
    array(['DS1', 'Artifact', 'DS2'], dtype=object)
    """

    clusters = sorted(event_metrics["DS_label"].dropna().unique(), key=str)
    outlier_selection = _normalize_outlier_selection(clusters, exclude_outliers)
    basepath = _resolve_session_basepath(event_metrics, ds)

    if ds is not None and basepath is None:
        csd_all = ds["csd"].values
        event_mat = ds["lfp"].values
        coords = ds.coords["channel_depth"].values
        lags = ds.coords["lag"].values
        brain_region = ds.coords["brain_region"].values

    def build_figure(plot_metrics, exclusion_policy):
        if plot_metrics.empty:
            raise ValueError("No events are available for this plot.")
        if basepath is not None:
            cluster_averages, shank_layout, cluster_counts = (
                _load_hilar_cluster_averages(
                    event_metrics=plot_metrics,
                    basepath=basepath,
                    exclude_outliers=exclusion_policy,
                    window=window,
                )
            )
            built_fig, built_axes = plot_cluster_csd_by_shank(
                basepath=basepath,
                cluster_averages=cluster_averages,
                shank_layout=shank_layout,
                cluster_counts=cluster_counts,
                method=method,
                scale_factor=scale_factor,
                cmap=cmap,
                get_csd_kwargs=get_csd_kwargs,
            )
            plotted_clusters = list(cluster_averages)
        else:
            positions = event_metrics.index.isin(plot_metrics.index)
            subset_metrics = event_metrics.loc[positions].copy()
            subset_event_mat = event_mat[:, :, positions]
            subset_csd = csd_all[:, :, positions]
            if isinstance(exclusion_policy, dict) or exclusion_policy:
                keep = ~_outlier_exclusion_mask(subset_metrics, exclusion_policy)
                subset_metrics = subset_metrics.loc[keep]
                subset_event_mat = subset_event_mat[:, :, keep.to_numpy()]
                subset_csd = subset_csd[:, :, keep.to_numpy()]
            built_fig, built_axes = plot_cluster_csd_with_lfp(
                event_metrics=subset_metrics,
                event_mat=subset_event_mat,
                csd_all=subset_csd,
                coords=coords,
                lags=lags,
                brain_region=brain_region,
                exclude_outliers=False,
            )
            plotted_clusters = sorted(subset_metrics["DS_label"].unique(), key=str)

        for axis, cluster in zip(np.atleast_1d(built_axes), plotted_clusters):
            diagnostic = _cluster_outlier_diagnostic_text(event_metrics, cluster)
            axis.set_title(f"{axis.get_title()}\n{diagnostic}")
        return built_fig

    fig = build_figure(event_metrics, outlier_selection)
    plt.close(fig)

    app = QApplication.instance()

    if app is None:
        app = QApplication([])

    dialog = QDialog()

    dialog.setWindowTitle("Cluster Labeling")

    dialog.resize(1450, 900)

    main_layout = QVBoxLayout(dialog)

    # -----------------------------------
    # Embed matplotlib figure
    # -----------------------------------

    canvas = FigureCanvas(fig)

    main_layout.addWidget(canvas)

    # -----------------------------------
    # Cluster dropdowns
    # -----------------------------------

    dropdowns = {}
    write_in_fields = {}

    for cluster in clusters:
        row = QHBoxLayout()

        row.addWidget(QLabel(f"Cluster {cluster}:"))

        combo = QComboBox()

        combo.addItems(
            [
                "DS1",
                "DS2",
                "Write-in",
            ]
        )

        dropdowns[cluster] = combo

        row.addWidget(combo)

        write_in = QLineEdit()
        write_in.setPlaceholderText("Enter custom label")
        write_in.setEnabled(False)
        combo.currentTextChanged.connect(
            lambda selection, field=write_in: field.setEnabled(selection == "Write-in")
        )
        write_in_fields[cluster] = write_in
        row.addWidget(write_in)

        main_layout.addLayout(row)

    # -----------------------------------
    # Outlier controls and apply button
    # -----------------------------------

    outlier_windows = []

    def view_cluster_outliers():
        outlier_metrics = event_metrics.loc[
            event_metrics["is_mahal_outlier"].astype(bool)
        ]
        if outlier_metrics.empty:
            QMessageBox.information(
                dialog, "Cluster outliers", "No Mahalanobis outliers were detected."
            )
            return
        try:
            outlier_fig = build_figure(outlier_metrics, False)
        except ValueError as exc:
            QMessageBox.warning(dialog, "Unable to plot outliers", str(exc))
            return
        plt.close(outlier_fig)
        viewer = QDialog(dialog)
        viewer.setWindowTitle("Cluster Outliers")
        viewer.resize(1350, 800)
        viewer_layout = QVBoxLayout(viewer)
        viewer_layout.addWidget(FigureCanvas(outlier_fig))
        close_button = QPushButton("Close")
        close_button.clicked.connect(viewer.close)
        viewer_layout.addWidget(close_button)
        outlier_windows.append(viewer)
        viewer.destroyed.connect(
            lambda *_args, window=viewer: (
                outlier_windows.remove(window) if window in outlier_windows else None
            )
        )
        viewer.show()
        viewer.raise_()

    def configure_outlier_exclusion():
        chooser = QDialog(dialog)
        chooser.setWindowTitle("Outlier Exclusion by Cluster")
        chooser_layout = QVBoxLayout(chooser)
        explanation = QLabel(
            "Save the selection here, then click Apply Labels to mark those "
            "outliers as flagged when saving. All event timestamps remain; "
            "the summary plot will not refresh."
        )
        explanation.setWordWrap(True)
        chooser_layout.addWidget(explanation)
        checkboxes = {}
        for cluster in clusters:
            checkbox = QCheckBox(
                f"Flag Cluster {cluster} Mahalanobis outliers for exclusion"
            )
            checkbox.setChecked(outlier_selection[cluster])
            checkboxes[cluster] = checkbox
            chooser_layout.addWidget(checkbox)

        button_row = QHBoxLayout()
        apply_selection = QPushButton("Save Selection")
        cancel_selection = QPushButton("Cancel")
        button_row.addWidget(apply_selection)
        button_row.addWidget(cancel_selection)
        chooser_layout.addLayout(button_row)

        def apply_outlier_selection():
            candidate = {
                cluster: checkboxes[cluster].isChecked() for cluster in clusters
            }
            outlier_selection.update(candidate)
            chooser.accept()

        apply_selection.clicked.connect(apply_outlier_selection)
        cancel_selection.clicked.connect(chooser.reject)
        chooser.exec()

    outlier_button_row = QHBoxLayout()
    view_outliers_button = QPushButton("View Cluster Outliers")
    configure_outliers_button = QPushButton("Configure Outlier Exclusion...")
    view_outliers_button.clicked.connect(view_cluster_outliers)
    configure_outliers_button.clicked.connect(configure_outlier_exclusion)
    outlier_button_row.addWidget(view_outliers_button)
    outlier_button_row.addWidget(configure_outliers_button)
    main_layout.addLayout(outlier_button_row)

    apply_button = QPushButton("Apply Labels")

    main_layout.addWidget(apply_button)

    result_holder = {"event_metrics": None}

    def apply_labels():
        cluster_map = {}
        for cluster in clusters:
            try:
                cluster_map[cluster] = _resolve_cluster_label(
                    dropdowns[cluster].currentText(),
                    write_in_fields[cluster].text(),
                )
            except ValueError as exc:
                write_in_fields[cluster].setFocus()
                QMessageBox.warning(
                    dialog,
                    "Missing write-in label",
                    f"Cluster {cluster}: {exc}",
                )
                return

        relabeled = event_metrics.copy()
        original_cluster = relabeled["DS_label"].copy()
        relabeled["exclude_mahal_outlier"] = relabeled["is_mahal_outlier"].astype(
            bool
        ) & original_cluster.map(outlier_selection).fillna(False).astype(bool)
        relabeled["DS_label"] = relabeled["DS_label"].map(cluster_map)

        print("\nApplied mapping:")

        for k, v in cluster_map.items():
            print(f"Cluster {k} -> {v}")

        result_holder["event_metrics"] = relabeled

        for viewer in tuple(outlier_windows):
            viewer.close()
        plt.close(fig)

        dialog.accept()

    apply_button.clicked.connect(apply_labels)

    dialog.setWindowFlags(dialog.windowFlags() | Qt.WindowStaysOnTopHint)
    dialog.show()
    dialog.raise_()
    dialog.activateWindow()

    # Remove the "always on top" flag so it doesn't stay pinned forever
    dialog.setWindowFlags(dialog.windowFlags() & ~Qt.WindowStaysOnTopHint)
    dialog.show()

    dialog.exec()

    return result_holder["event_metrics"]


def save_ds_epoch(
    ds_epoch: nel.EpochArray,
    detection_channel: int,
    noise_channel: int | float,
    shank: int,
    basepath: str,
    event_type: str,
    peak_voltage: np.ndarray,
    eventIDlabels: np.ndarray,  # cluster assignments
    detection_window: float = 0.025,  # in seconds
    flagged: np.ndarray | None = None,
    overwrite: bool = False,
    *,
    sink_features: pd.DataFrame | None = None,
    detector_settings: dict | None = None,
):
    """
    Save detected dentate spike events as a CellExplorer-compatible
    MATLAB events file.

    This function converts a nelpy EpochArray containing event timestamps
    into the CellExplorer events structure. Event metadata including
    detector parameters, channels, shank information, amplitudes, and
    durations are stored in a nested MATLAB struct.

    Parameters
    ----------
    ds_epoch : nelpy.EpochArray
        EpochArray containing event boundaries. Shape should be
        (n_events, 2), where each row contains [start_time, stop_time].

    detection_channel : int
        Channel used for event detection.

    noise_channel : int
        Reference/noise channel used during event detection.

    shank : int
        Probe shank containing the detected events.

    basepath : str
        Recording session directory where the MATLAB file will be saved.

    event_type : str
        Event label used as the MATLAB struct name.
        Examples: "DS1", "DS2".

    peak_voltage : np.ndarray
        Peak voltage amplitude for each event.

    eventIDlabels : np.ndarray
        Cluster assignments for each event.

    detection_window : float, optional
        Time around peak used in detection. Default is 0.025 seconds,
        giving a window of [-0.025, 0.025] around the peak.

    flagged : np.ndarray, optional
        One-based flagged event indices, saved as a MATLAB column vector.

    overwrite : bool, optional
        If True, rename an existing event file by adding "_original"
        before ".events.mat", then save the new events. Default is False.
        If the backup already exists, warn and replace the current event file
        without changing the existing backup.

    sink_features : pandas.DataFrame or None, optional
        Event-aligned columns ``sink_peak``, ``sink_depth``, ``sink_duration``,
        and ``sink_peak_lag`` in the same row order as ``ds_epoch.peaks``.
        Save available columns without changing their detector units. Omitted
        columns remain absent for compatibility with older detector outputs.

    Returns
    -------
    None
        Saves a `.events.mat` file to the session directory.

    Notes
    -----
    The output format follows the CellExplorer event structure:

    event_type
        ├── timestamps
        ├── peaks
        ├── amplitudes
        ├── duration
        ├── center
        └── detectorinfo
            ├── detectorname
            ├── detection_channel
            ├── noise_channel
            ├── shank
            └── detectionparms

    v0: original version
    v1: added
    """

    print(event_type)
    filename = os.path.join(
        basepath, os.path.basename(basepath) + f".{event_type}.events.mat"
    )

    event_label = f"{event_type}"

    print("Saving:", filename)
    print("event_label:", event_label)

    data = {}
    data[event_label] = {}
    data[event_label]["detectorinfo"] = {}
    data[event_label]["detectorinfo"]["detectorname"] = "dentate_spikes.detection.main"
    data[event_label]["detectorinfo"]["version"] = "0.1.0"
    data[event_label]["timestamps"] = ds_epoch.data
    data[event_label]["peaks"] = ds_epoch.peaks
    data[event_label]["amplitudes"] = peak_voltage
    data[event_label]["amplitudeUnits"] = "z"
    if sink_features is not None:
        for feature in DS_SINK_FEATURES:
            if feature in sink_features:
                values = sink_features[feature].to_numpy().reshape(-1)
                if values.size != np.asarray(ds_epoch.peaks).size:
                    raise ValueError(f"{feature} must have one value per event.")
                data[event_label][feature] = values
    data[event_label]["eventID"] = []
    data[event_label]["eventIDlabels"] = eventIDlabels
    data[event_label]["eventIDbinary"] = []
    data[event_label]["duration"] = ds_epoch.durations.T
    data[event_label]["center"] = np.median(ds_epoch.data, axis=1).T
    data[event_label]["detectorinfo"]["detectionparms"] = {}
    data[event_label]["detectorinfo"]["detectionparms"]["detection_window"] = np.array(
        [-detection_window, detection_window]
    ).T
    data[event_label]["detectorinfo"]["detectionparms"]["filter_range"] = np.array(
        [5, 50]
    ).T
    settings = detector_settings or {}
    params = data[event_label]["detectorinfo"]["detectionparms"]
    params["threshold"] = settings.get("peak_thresh", 3)
    for key in (
        "threshold_method",
        "detection_layer",
        "noise_rejection_enabled",
        "ied_annotation_available",
        "ied_padding_s",
        "ied_exclusion_padding_s",
        "exclude_fast_sinks",
        "fast_sink_threshold_s",
        "rolling_window_s",
        "rolling_step_s",
        "sink_search_window_s",
    ):
        if key in settings:
            params[key] = settings[key]

    data[event_label]["detectorinfo"]["detectionintervals"] = []
    data[event_label]["detectorinfo"]["detection_channel"] = detection_channel
    data[event_label]["detectorinfo"]["noise_channel"] = noise_channel
    data[event_label]["detectorinfo"]["shank"] = shank

    if flagged is not None:
        data[event_label]["flagged"] = np.asarray(flagged).reshape(-1, 1)

    if os.path.exists(filename):
        if not overwrite:
            raise FileExistsError(
                f"Event file already exists: {filename}. "
                "Use overwrite=True to back it up and save new events."
            )

        original_filename = os.path.join(
            basepath,
            os.path.basename(basepath) + f".{event_type}_original.events.mat",
        )

        if os.path.exists(original_filename):
            warnings.warn(
                f"Backup already exists: {original_filename}. "
                f"Preserving that backup and overwriting {filename} without "
                "creating another backup.",
                UserWarning,
                stacklevel=2,
            )
        else:
            os.rename(filename, original_filename)
            print("Original saved as:", original_filename)

    savemat(filename, data, long_field_names=True)


def annotate_event_clusters(
    detect_events_output: str | None = None,
    event_metrics: pd.DataFrame | None = None,
    ds: xr.Dataset | None = None,
    save_output: bool = True,
    overwrite: bool = False,
):
    """Label detected events and optionally save CellExplorer event files.

    Parameters
    ----------
    detect_events_output : str or None
        Pickle file containing ``(event_metrics, ds)`` from detection.main().
        When supplied, its contents take precedence over the in-memory inputs.
    event_metrics : pandas.DataFrame or None
        Detected event metrics. Required with ``ds`` when no pickle is given.
    ds : xarray.Dataset or None
        Event-aligned dataset containing the LFP and session basepath.
    save_output : bool, default True
        If True, save one ``.events.mat`` file per distinct label to the
        session basepath, flagging outliers selected for exclusion in the GUI.
        If False, return the labels without writing files.

    Returns
    -------
    pandas.DataFrame or None
        Closing the dialog without applying labels returns None and saves nothing.
        Event metrics with assigned ``DS_label`` values and an
        ``exclude_mahal_outlier`` column. All event rows remain in this table
        and in the saved event files; selected outliers are recorded as
        one-based ``flagged`` indices in those files.
    """
    if detect_events_output is not None:
        with open(detect_events_output, "rb") as f:
            event_metrics, ds = pickle.load(f)

    if event_metrics is None or ds is None:
        raise ValueError("event_metrics and ds must be provided")
    if not isinstance(save_output, bool):
        raise TypeError("save_output must be True or False")

    event_metrics_labeled = label_cluster_averages(event_metrics=event_metrics, ds=ds)
    if event_metrics_labeled is None or not save_output:
        return event_metrics_labeled

    basepath = ds["lfp"].coords["basepath"].item()
    shank = int(ds["lfp"].attrs["shank"])
    labels = event_metrics_labeled["DS_label"].unique()
    if len({str(label).casefold() for label in labels}) != len(labels):
        raise ValueError("Labels differing only by case could overwrite the same file.")
    if not overwrite:
        for label in labels:
            filename = os.path.join(
                basepath, f"{os.path.basename(basepath)}.{label}.events.mat"
            )
            if os.path.exists(filename):
                raise FileExistsError(
                    f"Event file already exists: {filename}. No files saved."
                )
    for label in labels:
        cluster_df = event_metrics_labeled.loc[
            event_metrics_labeled["DS_label"] == label
        ]
        ds_epoch = nel.EpochArray(np.array([cluster_df.start, cluster_df.stop]).T)
        ds_epoch.peaks = cluster_df.peak.values
        outlier_idx = cluster_df.get(
            "exclude_mahal_outlier", cluster_df["is_mahal_outlier"]
        ).to_numpy(dtype=bool)
        flagged = np.array(np.where(outlier_idx)[0] + 1, dtype=np.float64).reshape(
            -1, 1
        )

        save_ds_epoch(
            ds_epoch=ds_epoch,
            detection_channel=int(cluster_df.detection_channel.values[0]),
            noise_channel=cluster_df.noise_channel.values[0],
            shank=shank,
            basepath=basepath,
            event_type=cluster_df["DS_label"].values[0],
            peak_voltage=cluster_df["amplitude"].values,
            eventIDlabels=cluster_df["cluster"].values,
            detection_window=ds.attrs.get("event_lag", 0.025),
            detector_settings=ds.attrs,
            flagged=flagged,
            overwrite=overwrite,
            sink_features=cluster_df.filter(items=DS_SINK_FEATURES),
        )

    return event_metrics_labeled
