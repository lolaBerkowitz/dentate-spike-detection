from pathlib import Path
import warnings

# io and plotting

# CSD
import numpy as np
import pandas as pd
import xarray as xr

# from elephant.current_source_density import estimate_csd
from neuro_py.io import loading
from neuro_py.process.intervals import in_intervals
from neuro_py.process.peri_event import event_triggered_average_fast

# Spike detection
from neurodsp.filt import filter_signal
from scipy.ndimage import binary_closing, gaussian_filter1d
from scipy.signal import find_peaks, iirnotch
from scipy.stats import mode
from dentate_spikes import clustering
from . import selection
from dentate_spikes.csd import compute_event_csd
from dentate_spikes.io import load_ied_events


def _filter_detected_events(peaks, properties, keep):
    """Apply one event mask to peak times and every detector property."""
    peaks = np.asarray(peaks)
    keep = np.asarray(keep, dtype=bool)
    if keep.shape != (peaks.size,):
        raise ValueError("keep must contain one value per detected peak")

    filtered = {}
    for key, values in properties.items():
        values = np.asarray(values)
        if values.ndim == 0 or values.shape[0] != peaks.size:
            raise ValueError(
                f"Detector property {key!r} does not align with detected peaks."
            )
        filtered[key] = values[keep]
    return peaks[keep], filtered


def _exclude_noise_peaks(peaks, properties, events, padding_s=0.015):
    """Remove peaks inside noise event intervals expanded on both sides."""
    if not np.isfinite(padding_s) or padding_s < 0:
        raise ValueError(
            "noise event exclusion padding must be finite and non-negative"
        )
    peaks = np.asarray(peaks, dtype=float)
    excluded = np.zeros(peaks.size, dtype=bool)
    if events is None or events.empty:
        unchanged = {key: np.asarray(value) for key, value in properties.items()}
        return peaks, unchanged, excluded
    if not {"start", "stop"}.issubset(events):
        raise ValueError("Noise events must contain start and stop columns")

    intervals = events[["start", "stop"]].to_numpy(dtype=float)
    if not np.isfinite(intervals).all() or np.any(intervals[:, 1] < intervals[:, 0]):
        raise ValueError("noise event intervals must contain finite, ordered bounds")
    order = np.argsort(peaks)
    bounds = intervals + np.array([-padding_s, padding_s])
    excluded[order] = in_intervals(peaks[order], bounds)
    kept_peaks, kept_properties = _filter_detected_events(peaks, properties, ~excluded)
    return kept_peaks, kept_properties, excluded


def _exclude_annotated_ied_peaks(peaks, properties, ied_events, padding_s=0.015):
    """Compatibility wrapper for older IED-specific callers."""
    return _exclude_noise_peaks(peaks, properties, ied_events, padding_s)


def _molecular_grid_rows(
    mapped_channels, grid_depths, channel_tags, molecular_channels=None
):
    """Map molecular-layer channel metadata onto the kCSD depth grid."""
    grid_depths = np.asarray(grid_depths, dtype=float).reshape(-1)
    channel_depths = (
        mapped_channels["y"].to_numpy(dtype=float) - float(mapped_channels["y"].max())
    ) * -1
    regions = mapped_channels["region"].astype(str)
    molecular = regions.str.contains("DGmol|molecular", case=False, regex=True)

    if molecular_channels is not None and np.size(molecular_channels):
        molecular = mapped_channels.channels.isin(molecular_channels)
    elif not molecular.any():
        molecular = mapped_channels.channels.isin(
            selection.tagged(channel_tags or {}, "Mol")
        )
    if not molecular.any():
        raise ValueError(
            "Fast-sink filtering requires a DGmol/molecular region or a Mol channel tag "
            "on the selected shank."
        )

    # A folded traversal can contain two anatomically separate molecular bands.
    # Never span the intervening granule layer and hilus with a single interval.
    order = np.argsort(channel_depths)
    positions = np.flatnonzero(molecular.to_numpy()[order])
    groups = np.split(positions, np.flatnonzero(np.diff(positions) > 1) + 1)
    rows = []
    for group in groups:
        depths = channel_depths[order[group]]
        hit = np.flatnonzero(
            (grid_depths >= depths.min()) & (grid_depths <= depths.max())
        )
        if not hit.size:
            hit = [int(np.argmin(np.abs(grid_depths - depths.mean())))]
        rows.extend(hit)
    return np.unique(rows)


def _interpolate_crossing(t0, y0, t1, y1, threshold):
    """Linearly interpolate a threshold crossing between adjacent samples."""
    if y1 == y0:
        return float((t0 + t1) / 2)
    fraction = (threshold - y0) / (y1 - y0)
    return float(t0 + fraction * (t1 - t0))


def measure_csd_sink_features(
    csd_all,
    lags,
    grid_depths,
    molecular_rows,
    search_window_s=0.015,
):
    """Measure peak inward CSD and its contiguous half-maximum duration."""
    csd_all = np.asarray(csd_all, dtype=float)
    lags = np.asarray(lags, dtype=float).reshape(-1)
    grid_depths = np.asarray(grid_depths, dtype=float).reshape(-1)
    molecular_rows = np.asarray(molecular_rows, dtype=int).reshape(-1)
    if csd_all.ndim != 3 or csd_all.shape[:2] != (grid_depths.size, lags.size):
        raise ValueError("csd_all must have shape depth x time x event")
    if molecular_rows.size == 0 or np.any(
        (molecular_rows < 0) | (molecular_rows >= grid_depths.size)
    ):
        raise ValueError("molecular_rows must select at least one CSD grid row")
    if not np.isfinite(search_window_s) or search_window_s <= 0:
        raise ValueError("sink search window must be positive and finite")
    search = np.abs(lags) <= search_window_s
    if not search.any():
        raise ValueError("sink search window does not contain a CSD sample")

    n_events = csd_all.shape[2]
    sink_peak = np.full(n_events, np.nan)
    sink_duration = np.full(n_events, np.nan)
    sink_depth = np.full(n_events, np.nan)
    sink_peak_lag = np.full(n_events, np.nan)
    sink_duration_valid = np.zeros(n_events, dtype=bool)
    search_indices = np.flatnonzero(search)

    for event in range(n_events):
        # Slice the event first: indexing rows on the full cube copies every
        # event on each iteration, making this loop quadratic in event count.
        slab = csd_all[:, :, event][np.ix_(molecular_rows, search_indices)]
        if not np.isfinite(slab).all():
            continue
        local_depth, local_time = np.unravel_index(np.argmin(slab), slab.shape)
        peak_value = -float(slab[local_depth, local_time])
        if peak_value <= 0:
            sink_peak[event] = 0.0
            continue

        depth_row = int(molecular_rows[local_depth])
        peak_index = int(search_indices[local_time])
        inward = np.maximum(-csd_all[depth_row, :, event], 0.0)
        if not np.isfinite(inward).all():
            continue
        half_height = peak_value / 2
        left = peak_index
        right = peak_index
        while left > 0 and inward[left - 1] >= half_height:
            left -= 1
        while right < inward.size - 1 and inward[right + 1] >= half_height:
            right += 1

        sink_peak[event] = peak_value
        sink_depth[event] = grid_depths[depth_row]
        sink_peak_lag[event] = lags[peak_index]
        if left == 0 or right == inward.size - 1:
            continue
        left_crossing = _interpolate_crossing(
            lags[left - 1], inward[left - 1], lags[left], inward[left], half_height
        )
        right_crossing = _interpolate_crossing(
            lags[right], inward[right], lags[right + 1], inward[right + 1], half_height
        )
        duration = right_crossing - left_crossing
        if np.isfinite(duration) and duration >= 0:
            sink_duration[event] = duration
            sink_duration_valid[event] = True

    return pd.DataFrame(
        {
            "sink_peak": sink_peak,
            "sink_duration": sink_duration,
            "sink_depth": sink_depth,
            "sink_peak_lag": sink_peak_lag,
            "sink_duration_valid": sink_duration_valid,
        }
    )


def _fast_sink_mask(sink_features, threshold_s=0.010):
    """Identify valid sink durations strictly shorter than the threshold."""
    if not np.isfinite(threshold_s) or threshold_s <= 0:
        raise ValueError("fast sink threshold must be positive and finite")
    required = {"sink_duration", "sink_duration_valid"}
    missing = required.difference(sink_features.columns)
    if missing:
        raise ValueError(f"sink_features is missing columns: {sorted(missing)}")
    return sink_features["sink_duration_valid"].to_numpy(dtype=bool) & (
        sink_features["sink_duration"].to_numpy(dtype=float) < threshold_s
    )


def _resolve_channel(value, tags, tag, parameter):
    """Convert a single CellExplorer tag to a Python index, or use an override."""
    from_tag = value is None
    if from_tag:
        value = (tags.get(tag) or {}).get("channels", [])
    values = np.asarray(value).reshape(-1)
    if (
        values.size != 1
        or values.dtype.kind not in "iuf"
        or not np.isfinite(values[0])
        or not float(values[0]).is_integer()
        or values[0] < int(from_tag)
    ):
        raise ValueError(
            f"Expected one positive one-based '{tag}' channel in session.channelTags "
            f"or an explicit zero-based {parameter}. Got {value!r}."
        )
    return int(values[0]) - int(from_tag)


def main(
    basepath: str,
    detection_channel: int | None = None,
    noise_channel: int | None = None,
    roi: str = "CA1slm|DG|Dg|Dentate",
    event_lag: float = 0.025,
    n_components: int = 4,
    peak_thresh: float = 3,
    threshold_method: str = "rolling_mad",
    rolling_window_s: float = 10.0,
    rolling_step_s: float = 0.5,
    ied_padding_s: float = 0.1,
    ied_exclusion_padding_s: float = 0.015,
    exclude_fast_sinks: bool = True,
    fast_sink_threshold_s: float = 0.010,
    sink_search_window_s: float = 0.015,
    detection_layer: str = "hilar",
    reject_noise: bool = True,
    plot_model: bool = True,
    *,
    noise_events="auto",
    noise_baseline_padding_s=None,
    noise_exclusion_padding_s=None,
    use_channel_tags=True,
    bad_channels=None,
    hilar_channel=None,
    molecular_channels=None,
    csd_layout="legacy",
    max_hilar_channels=4,
    shank=None,
):
    """
    Detect low-EMG dentate spike candidates and cluster their CSD profiles.

    Cluster numbers are session-specific and require anatomical review before
    assigning DS1 or DS2. This function returns results in memory.


    Pipeline steps:
        1. Detect positive hilar peaks or both polarities on a molecular channel.
        2. Identify the best shank and electrode layout within the target ROI.
        3. Extract peri-event LFP windows across all channels on that shank.
        4. Select kCSD parameters once and apply a shared kernel to all events.
        5. Reduce the mean center CSD via PCA and identify cluster identities using GMM
        6. Package results into a DataFrame (event_metrics) and an xarray Dataset.


    Parameters
    ----------
    basepath : str
        Path to the session directory containing LFP, channel map, and
        metadata files.
    detection_channel : int
        Zero-based channel index used for event peak detection. If omitted,
        use the ``Hil`` or ``Mol`` tag according to ``detection_layer``.
    detection_layer : {"hilar", "molecular"}, optional
        Default ``"hilar"`` preserves positive-peak detection. ``"molecular"``
        detects absolute normalized peaks (negative DS2 and positive DS1).
        Both polarities must exceed ``peak_thresh``; this does not assign DS labels.
    noise_channel : int
        Zero-based noise reference. Defaults to the RippleNoise tag.
    reject_noise : bool, optional
        Use RippleNoise when available. False explicitly disables artifact
        rejection. A missing reference warns and continues without rejection.
    noise_events : False, "auto", str, sequence of str, EpochArray or DataFrame
        False or None skips annotation loading, baseline masking and peak exclusion.
        "auto" preserves automatic IED discovery. Explicit CellExplorer names
        (e.g. ["IED", "optoStim"]) must exist. Intervals use seconds on
        the recording clock. DataFrames need start and stop columns.
    noise_baseline_padding_s, noise_exclusion_padding_s : float, optional
        Seconds of padding for the rolling baseline and peak exclusion respectively.
        Defaults to legacy ied_padding_s and ied_exclusion_padding_s.
    use_channel_tags : bool
        False ignores channelTags. Provide detection_channel explicitly.
    bad_channels : sequence of int, optional
        Additional zero-based references excluded from CSD and review.
    hilar_channel : int, optional
        Hilar depth anchor for molecular detection. Hilar mode uses detection_channel.
    molecular_channels : sequence of int, optional
        Select a molecular band for sink measurement using mapped contact IDs.
    csd_layout : {"legacy", "upper", "above_hilar", "through_hilar", "both"}
        Legacy preserves the historical mapping. Upper stops at the first hilar
        band. Above/through use all eligible contacts above/excluding or through/
        including the anchor. Both keeps eligible contacts on both blades.
    max_hilar_channels : int or None
        Cap for legacy, upper and both. None keeps all hilar contacts.
    shank : int, optional
        Restrict CSD to this shank. By default use the selected detection shank.
    plot_model : bool, optional
        Plot the cross-validation scores. Disable for batch processing.
    roi : str, optional
        Pipe-delimited regex pattern for selecting the brain region of
        interest when mapping channels to shanks.
        Default is ``"CA1slm|DG|Dg|Dentate"``.
    event_lag : float, optional
        Seconds extracted on each side of the peak (default 0.025).
    n_components : int, optional
        Maximum number of principal components considered during joint
        PCA/GMM cross-validation. The selected number may be smaller.
        Default is ``4``.
    peak_thresh : float, optional
        Threshold for peak detection. Default is ``3`` units of the selected
        scale (session SD or rolling MAD-based robust SD).
    threshold_method : {"global_sd", "rolling_mad"}, optional
        Use the original session-wide mean and SD or a rolling median and
        MAD-based scale. The rolling baseline excludes annotated IEDs but
        still detects peaks near them.
    rolling_window_s, rolling_step_s : float, optional
        Width and update step of the rolling baseline in seconds. Used only
        when ``threshold_method="rolling_mad"``.
    ied_padding_s : float, optional
        Seconds excluded on either side of annotated IED intervals when
        estimating the rolling baseline. Does not exclude peak candidates.
    ied_exclusion_padding_s : float, optional
        Seconds added to both sides of annotated IED intervals when removing
        detected event candidates. Default is 0.015.
    exclude_fast_sinks : bool, optional
        Exclude events whose molecular CSD sink has a valid contiguous
        half-maximum duration shorter than ``fast_sink_threshold_s`` before
        PCA/GMM fitting. Default is True.
    fast_sink_threshold_s : float, optional
        Strict upper duration threshold for rapid-sink exclusion. Default is
        0.010 seconds.
    sink_search_window_s : float, optional
        Half-width around the event alignment used to locate the molecular
        sink peak. Default is 0.015 seconds.
    Returns
    -------
    event_metrics : pandas.DataFrame
        One row per detected event with columns:
        - ``peak``               – event peak time (s)
        - ``amplitude``          – peak height in units of the selected scale
        - ``filtered_peak_voltage`` – peak in the filtered LFP's native units
        - ``sink_peak``          – peak inward molecular-layer CSD magnitude
        - ``sink_duration``      – contiguous CSD sink half-maximum width (s)
        - ``DS_label``           – selected GMM component label
        - ``csd_mean_influence`` – normalized leave-one-out mean-CSD influence
        - ``detection_channel``  – channel used for detection (echo of input)
        - ``noise_channel``      – noise reference channel (echo of input)
        - ``basepath``           – path to session directory


    ds : xarray.Dataset
        Dataset with four data variables:


        ``csd`` – shape ``(grid_point, time, event)``
            kCSD estimates aligned to each event, with coordinates for
            lag, depth, event index, peak time, and basepath.


        ``lfp`` – shape ``(channel, time, event)``
            Raw LFP snippets aligned to each event, with coordinates for
            lag, channel number, channel depth, event index, peak time,
            and basepath.

        ``pca`` – shape ``(event, component)``
            PCA scores for each event computed from the event-averaged CSD,
            with coordinates for event index and principal component.

        ``recon_pca`` – shape ``(event, grid_point)``
            Reconstructed center CSD profile at each estimated depth.


    Notes
    -----
    - The CSD is averaged over a ±2.4 ms window around each event peak
      before PCA to capture the spatial pattern at the sharpest deflection.
    - Adapted from approach in :cite: Farrell et al., 2024 doi:10.1038/s41586-024-07192-8

    - 10/03/2026 update v1 Added rolling-MAD thresholds with IED-excluded baselines, molecular-layer polarity detection,
      continuous low-EMG bout handling, and expanded amplitude and detection metadata.

    By Laura Berkowitz, Shuwen Ding 2026
    """
    basepath = str(Path(basepath))
    if detection_layer not in {"hilar", "molecular"}:
        raise ValueError("detection_layer must be 'hilar' or 'molecular'")
    if not np.isfinite(event_lag) or event_lag <= 0:
        raise ValueError("event_lag must be positive and finite")
    if not isinstance(exclude_fast_sinks, (bool, np.bool_)):
        raise TypeError("exclude_fast_sinks must be True or False")
    if not np.isfinite(fast_sink_threshold_s) or fast_sink_threshold_s <= 0:
        raise ValueError("fast_sink_threshold_s must be positive and finite")
    tags = selection.channel_tags(basepath, use_channel_tags)
    bad = sorted(
        set(selection.tagged(tags, "Bad"))
        | set(selection.channels(bad_channels, "bad_channels"))
    )
    channel_tag = "Hil" if detection_layer == "hilar" else "Mol"
    if detection_layer == "hilar" and detection_channel is None:
        detection_channel = hilar_channel
    detection_channel = _resolve_channel(
        detection_channel, tags, channel_tag, "detection_channel"
    )
    if not isinstance(reject_noise, (bool, np.bool_)):
        raise TypeError("reject_noise must be True or False")
    reference = (tags.get("RippleNoise") or {}).get("channels")
    if not reject_noise or (
        noise_channel is None and (reference is None or np.size(reference) == 0)
    ):
        noise_channel = None
        warnings.warn(
            "Noise-channel rejection disabled. Check candidates for artifacts.",
            RuntimeWarning,
            stacklevel=2,
        )
    else:
        noise_channel = _resolve_channel(
            noise_channel, tags, "RippleNoise", "noise_channel"
        )
        if noise_channel == detection_channel:
            raise ValueError(
                "Choose a noise channel distinct from the detection channel."
            )

    if detection_channel in bad or noise_channel in bad:
        raise ValueError("Detection and reference channels must not be marked bad")
    if detection_layer == "hilar":
        if hilar_channel is not None and hilar_channel != detection_channel:
            raise ValueError("hilar_channel conflicts with the hilar detection_channel")
        hilar_channel = detection_channel
    elif hilar_channel is None and csd_layout in ("above_hilar", "through_hilar"):
        hilar_channel = _resolve_channel(None, tags, "Hil", "hilar_channel")

    mapped_channels = get_mapped_channels(
        basepath,
        roi=roi,
        shank=shank,
        use_channel_tags=False,
        bad_channels=bad,
        csd_layout=csd_layout,
        max_hilar_channels=max_hilar_channels,
        hilar_channel=hilar_channel,
        detection_channel=detection_channel,
    )
    if len(mapped_channels) < 2:
        raise ValueError(
            "CSD requires at least two usable contacts at distinct depths."
        )
    selection.warn_layer(mapped_channels, detection_channel, detection_layer)
    mol_ids = selection.channels(molecular_channels, "molecular_channels")
    if molecular_channels is not None and (
        not mol_ids or not set(mol_ids).issubset(mapped_channels.channels)
    ):
        raise ValueError(
            "molecular_channels must be a nonempty subset of mapped contacts"
        )
    if mol_ids:
        non_mol = mapped_channels.loc[
            mapped_channels.channels.isin(mol_ids)
            & ~mapped_channels.region.str.contains(
                "DGmol|molecular", case=False, na=False
            ),
            "channels",
        ]
        if len(non_mol):
            warnings.warn(
                f"Manual sink contacts {non_mol.tolist()} differ from molecular region labels.",
                RuntimeWarning,
            )
    if noise_baseline_padding_s is None:
        noise_baseline_padding_s = ied_padding_s
    if noise_exclusion_padding_s is None:
        noise_exclusion_padding_s = ied_exclusion_padding_s
    for pad in (noise_baseline_padding_s, noise_exclusion_padding_s):
        if not np.isfinite(pad) or pad < 0:
            raise ValueError("Noise-event padding must be finite and nonnegative")
    noise_table, source = selection.annotated_events(
        basepath, noise_events, load_ied_events
    )

    peaks, properties, fs = find_event_peaks(
        basepath,
        detection_channel,
        noise_channel,
        threshold=peak_thresh,
        threshold_method=threshold_method,
        rolling_window_s=rolling_window_s,
        rolling_step_s=rolling_step_s,
        ied_padding_s=noise_baseline_padding_s,
        ied_intervals=noise_table[["start", "stop"]].to_numpy(dtype=float),
        detection_layer=detection_layer,
    )
    n_detected_raw = len(peaks)
    if not n_detected_raw:
        raise ValueError(
            "No low-EMG peaks survived detection. Check channels, detection_layer and peak_thresh."
        )
    peaks, properties, noise_mask = _exclude_noise_peaks(
        peaks, properties, noise_table, padding_s=noise_exclusion_padding_s
    )
    if not len(peaks):
        raise ValueError(
            "No detected events remain after annotated noise-event exclusion"
        )

    # get the coordinates of the channels
    chan_map = mapped_channels["channels"].values
    shank = mapped_channels["shank"].values[0]

    event_mat, lags = get_peak_window(
        basepath,
        peaks,
        shank=shank,
        chan_map=chan_map.astype("int"),
        window=[-event_lag, event_lag],
    )

    # get channel coordinates from mapped_channels ( subtract max value and flip so that the top channel is 0)
    coords = (
        mapped_channels["y"].values[:, np.newaxis] - mapped_channels["y"].values.max()
    ) * -1

    if not np.isfinite(event_mat).all():
        raise ValueError(
            "Incomplete LFP windows. Check recording boundaries and event_lag."
        )
    # initialize the CSD array using the  KCSD
    csd_all = compute_event_csd(event_mat, coords, reuse_kernel=True)
    estm_x = np.linspace(0, coords.max(), csd_all.shape[0])
    molecular_rows = _molecular_grid_rows(mapped_channels, estm_x, tags, mol_ids)
    sink_features = measure_csd_sink_features(
        csd_all,
        lags,
        estm_x,
        molecular_rows,
        search_window_s=sink_search_window_s,
    )
    fast_sink_mask = _fast_sink_mask(sink_features, fast_sink_threshold_s)
    n_fast_sink_detected = int(fast_sink_mask.sum())
    n_fast_sink_excluded = int(fast_sink_mask.sum()) if exclude_fast_sinks else 0
    if exclude_fast_sinks and fast_sink_mask.any():
        keep = ~fast_sink_mask
        peaks, properties = _filter_detected_events(peaks, properties, keep)
        event_mat = event_mat[:, :, keep]
        csd_all = csd_all[:, :, keep]
        sink_features = sink_features.loc[keep].reset_index(drop=True)
    if not len(peaks):
        raise ValueError("No detected events remain after rapid-sink exclusion")
    # average the center (5ms) of the CSD
    csd_avg = np.mean(csd_all[:, (lags >= -0.0024) & (lags <= 0.0024), :], axis=1)

    # Select PCA dimensionality and GMM complexity jointly from CSD profiles.
    pca, best_model, _ = clustering.find_best_k(
        csd_avg.T,
        max_pca_components=n_components,
        plot_fig=plot_model,
    )
    X_pca = pca.transform(csd_avg.T)
    X_reconstructed = pca.inverse_transform(X_pca)

    # Clustering using the selected GMM
    DS_label = best_model.predict(X_pca)
    event_metrics = clustering.add_gmm_fit_metrics(X_pca, best_model, labels=DS_label)
    event_metrics["peak"] = peaks
    event_metrics["amplitude"] = properties["peak_heights"]
    event_metrics["filtered_peak_voltage"] = properties["filtered_peak_voltage"]
    event_metrics["threshold_method"] = threshold_method
    event_metrics["detection_layer"] = detection_layer
    event_metrics["start"] = properties["bounds"][:, 0]
    event_metrics["stop"] = properties["bounds"][:, 1]
    event_metrics["duration"] = properties["duration"]
    for column in sink_features:
        event_metrics[column] = sink_features[column].to_numpy()
    event_metrics["DS_label"] = DS_label
    event_metrics["detection_channel"] = detection_channel
    event_metrics["noise_channel"] = np.nan if noise_channel is None else noise_channel
    event_metrics["basepath"] = basepath
    event_metrics = clustering.add_csd_influence_metrics(event_metrics, csd_all)

    # Package individual event data into an xarray Dataset for downstream analysis

    # Convert large floating point arrays to float32
    csd_all = np.asarray(csd_all, dtype=np.float32)
    event_mat = np.asarray(event_mat, dtype=np.float32)
    X_pca = np.asarray(X_pca, dtype=np.float32)
    X_reconstructed = np.asarray(X_reconstructed, dtype=np.float32)

    # Convert coordinate arrays as well
    lags = np.asarray(lags, dtype=np.float32)
    estm_x = np.asarray(estm_x, dtype=np.float32)
    peaks = np.asarray(peaks, dtype=float)
    channel_depth = np.asarray(coords[:, 0], dtype=np.float32)

    csd_da = xr.DataArray(
        csd_all,
        dims=("grid_point", "time", "event"),
        coords={
            "lag": ("time", lags),  # within-event time, e.g. -0.5:0.5 sec
            "depth": (
                "grid_point",
                estm_x,
            ),  # depth values from the kCSD estimation grid
            "event": np.arange(csd_all.shape[2]),  # event index
            "peak_time": ("event", peaks),  # peak
            "basepath": basepath,  # session basepath
        },
        name="csd",
        attrs={
            "units": "KCSD",
            "description": "CSD aligned to hippocampal population events",
            "peak_time": "event peak on the recording clock (seconds)",
            "lag_units": "seconds",
            "depth_units": "KCSD estimation grid (micrometers)",
        },
    )

    lfp_da = xr.DataArray(
        event_mat,
        dims=("channel", "time", "event"),
        coords={
            "lag": ("time", lags),  # within-event time, e.g. -0.5:0.5 sec
            "channel_depth": (
                "channel",
                channel_depth,
            ),  # actual probe/channel depths in mm
            "channel_labels": ("channel", chan_map.astype(int)),  # actual channel label
            "event": np.arange(event_mat.shape[2]),  # event index
            "peak_time": ("event", peaks),  # peak for each event
            "brain_region": ("channel", mapped_channels["region"]),
            "basepath": basepath,  # session basepath
        },
        name="lfp",
        attrs={
            "units": "native LFP units",
            "description": "LFP aligned to hippocampal population events",
            "alignment": "event peak (events aligned by peak time)",
            "lag_units": "time relative to spike peak (i.e., seconds)",
            "channel_depth_units": "micrometers",
            "shank": shank,
            "fs": fs,
        },
    )

    pca_da = xr.DataArray(
        X_pca,
        dims=("event", "component"),
        coords={
            "event": np.arange(X_pca.shape[0]),  # matches event coord in csd_da/lfp_da
            "component": np.arange(X_pca.shape[1]),  # 0, 1, 2, 3 for n_components=4
        },
        name="pca_scores",
        attrs={
            "description": "PCA scores of averaged CSD (center ±2.4ms) per event",
            "explained_variance_ratio": pca.explained_variance_ratio_.tolist(),
        },
    )

    reconstructed_pca_da = xr.DataArray(
        X_reconstructed,
        dims=("event", "grid_point"),
        coords={
            "event": np.arange(
                X_reconstructed.shape[0]
            ),  # matches event coord in csd_da/lfp_da
        },
        name="reconstructed_pca",
        attrs={
            "description": "Reconstructed CSD from PCA scores",
        },
    )

    ds = xr.Dataset(
        {"csd": csd_da, "lfp": lfp_da, "pca": pca_da, "recon_pca": reconstructed_pca_da}
    )
    event_metrics.attrs["channel_selection"] = dict(
        bad_channels=bad,
        shank=int(shank),
        csd_layout=csd_layout,
        max_hilar_channels=max_hilar_channels,
        use_channel_tags=bool(use_channel_tags),
        molecular_channels=mol_ids,
        hilar_channel=hilar_channel,
    )
    is_ied = source in ("IED", "interictal_spikes_offline")
    ds.attrs.update(
        detector_version="0.2.1",
        **event_metrics.attrs["channel_selection"],
        threshold_method=threshold_method,
        peak_thresh=peak_thresh,
        detection_layer=detection_layer,
        event_lag=float(event_lag),
        noise_rejection_enabled=noise_channel is not None,
        n_detected_raw=int(n_detected_raw),
        noise_event_source=source,
        noise_events_enabled=source not in ("off", "unavailable"),
        n_noise_events=len(noise_table),
        n_noise_excluded=int(noise_mask.sum()),
        noise_baseline_padding_s=float(noise_baseline_padding_s),
        noise_exclusion_padding_s=float(noise_exclusion_padding_s),
        ied_annotation_available=is_ied,
        n_annotated_ied_events=len(noise_table) if is_ied else 0,
        n_annotated_ied_excluded=int(noise_mask.sum()) if is_ied else 0,
        ied_exclusion_padding_s=float(noise_exclusion_padding_s),
        exclude_fast_sinks=bool(exclude_fast_sinks),
        fast_sink_threshold_s=float(fast_sink_threshold_s),
        sink_search_window_s=float(sink_search_window_s),
        n_fast_sink_detected=n_fast_sink_detected,
        n_fast_sink_excluded=n_fast_sink_excluded,
        n_clustered_events=int(len(event_metrics)),
    )
    if threshold_method == "rolling_mad":
        ds.attrs.update(
            rolling_window_s=rolling_window_s,
            rolling_step_s=rolling_step_s,
            ied_padding_s=noise_baseline_padding_s,
        )

    return event_metrics, ds


def get_probe_metadata(basepath):
    """
    Load probe layout and brain regions, merge them, and return the merged DataFrame.

    Parameters
    ----------
    basepath : str
        The base path to the data.

    Returns
    -------
    pandas.DataFrame
        Merged DataFrame containing probe layout and brain regions.
    """
    probe_layout = loading.load_probe_layout(basepath)
    brain_regions = loading.load_brain_regions(basepath, out_format="DataFrame")

    brain_regions.drop(columns=["shank"], inplace=True)

    merged_df = probe_layout.merge(brain_regions, on="channels", how="left")

    return merged_df


def get_monotonic_channels(probe_metadata: pd.DataFrame):
    """
    keep the channels in the shank that are monotonically increasing

    Parameters
    ----------
    probe_metadata : pd.DataFrame
        DataFrame containing probe metadata limited to the shank and channels of interest.
    Returns
    -------
    np.array
        coordinates of the channels

    Dependencies
    ------------
    loading.load_probe_layout, numpy, quantities

    Laura Berkowitz, 2024
    """

    if probe_metadata.shape[0] < 2:
        return probe_metadata.reset_index(drop=True)

    # # get the coordinates of the channels
    coords = probe_metadata["y"].values[:, np.newaxis]

    # compute slope of coords, if negative, flip
    if np.diff(coords[:, 0])[0] < 0:
        coords = coords[::-1]

    # make them all positive
    coords = coords - coords.min()

    # remove non-monotonically varying channels
    remove_idx = np.where(np.diff(coords[:, 0]) > mode(np.diff(coords[:, 0]))[0])[0] + 1

    probe_metadata = probe_metadata.drop(remove_idx)

    return probe_metadata


def process_lfp(basepath):
    nChannels, fs, _, _ = loading.loadXML(basepath)

    lfp, ts = loading.loadLFP(
        basepath, n_channels=nChannels, channel=None, frequency=fs
    )

    return lfp, ts, fs


def notch_filter(fs=1250.0, f0=60.0, Q=30.0):
    # Design notch filter
    b, a = iirnotch(f0, Q, fs)

    return b, a


def reject_near_noise(peaks, peak_noise, fs, tol=0.002):
    """
    Identify peaks that are sufficiently separated from peaks on a noise channel.

    This function returns a boolean mask indicating which peaks are farther
    than ``gap`` seconds from the nearest peak detected on a noise channel.
    Peaks occurring within ``gap`` of any noise peak are rejected.

    Parameters
    ----------
    peaks : array_like of int
        Sample indices of detected peaks on the signal of interest. Must be
        sorted in ascending order.
    peak_noise : array_like of int
        Sample indices of detected peaks on the noise channel. Must be sorted
        in ascending order.
    fs : float
        Sampling frequency in Hz.
    tol : float, default=0.002 (in seconds)
        Minimum allowed temporal separation (seconds) between a signal peak
        and the nearest noise peak. Peaks within this interval are rejected.

    Returns
    -------
    keep_idx : ndarray of bool
        Boolean array of shape ``(len(peaks),)`` where ``True`` indicates the
        corresponding peak is farther than ``gap`` seconds from any noise peak
        and should be retained.

    Notes
    -----
    The function uses :func:`numpy.searchsorted` to efficiently locate the
    nearest neighboring noise peaks, resulting in an ``O(n log m)`` algorithm,
    where ``n`` is the number of signal peaks and ``m`` is the number of noise
    peaks.
    """
    # tolerance in samples
    tol = round(tol * fs)  # 2 ms

    # Find the nearest noise peak to each detection peak
    idx = np.searchsorted(peak_noise, peaks)

    # Distance to the noise peak on the left
    left_dist = np.full(len(peaks), np.inf)
    mask = idx > 0
    left_dist[mask] = peaks[mask] - peak_noise[idx[mask] - 1]

    # Distance to the noise peak on the right
    right_dist = np.full(len(peaks), np.inf)
    mask = idx < len(peak_noise)
    right_dist[mask] = peak_noise[idx[mask]] - peaks[mask]

    # Keep only peaks farther than 2 ms from any noise peak
    keep_idx = np.minimum(left_dist, right_dist) > tol

    return keep_idx


def get_event_boundaries(
    signal,
    peak_indices,
    fs,
    search_window=0.080,
    baseline_window=(0.040, 0.020),
    smooth_sigma=0.002,
    threshold_fraction=0.5,
    noise_threshold=1.5,
    bridge_gap=0.004,
):
    """
    Estimate start and stop indices for positive-going events.

    Parameters
    ----------
    signal : array-like, shape (n_samples,)
        Signal used to estimate event boundaries.
    peak_indices : array-like
        Integer sample indices of the detected event peaks.
    fs : float
        Sampling frequency (Hz).
    search_window : float, default=0.050
        Search window (seconds) on either side of each peak.
    baseline_window : tuple of float, default=(0.040, 0.020)
        Baseline interval (seconds) before each peak.
        For example, (0.040, 0.020) uses data from 40 ms to
        20 ms before the peak.
    smooth_sigma : float, default=0.002
        Standard deviation (seconds) of the Gaussian kernel used
        only for boundary detection.
    threshold_fraction : float, default=0.15
        Fraction of peak amplitude above baseline used as a threshold.
    noise_threshold : float, default=2.0
        Minimum threshold expressed in baseline MAD units.
    bridge_gap : float, default=0.004
        Maximum below-threshold gap (seconds) to bridge within an event.

    Returns
    -------
    start_idx : ndarray
        Start sample index of each event.
    stop_idx : ndarray
        Stop sample index of each event.
    smoothed : ndarray
        Smoothed signal used for boundary detection.
    """
    signal = np.asarray(signal)
    peak_indices = np.asarray(peak_indices, dtype=int)

    sigma_samples = smooth_sigma * fs
    smoothed = gaussian_filter1d(signal, sigma=sigma_samples)

    search_samples = int(search_window * fs)
    baseline_far = int(baseline_window[0] * fs)
    baseline_near = int(baseline_window[1] * fs)
    gap_samples = max(1, int(bridge_gap * fs))

    start_idx = np.full(len(peak_indices), -1, dtype=int)
    stop_idx = np.full(len(peak_indices), -1, dtype=int)

    for i, peak in enumerate(peak_indices):
        search_start = max(0, peak - search_samples)
        search_stop = min(len(signal), peak + search_samples + 1)

        baseline_start = max(0, peak - baseline_far)
        baseline_stop = max(baseline_start + 1, peak - baseline_near)

        baseline_segment = smoothed[baseline_start:baseline_stop]

        baseline = np.median(baseline_segment)

        mad = np.median(np.abs(baseline_segment - baseline))
        robust_sd = 1.4826 * mad

        peak_amplitude = smoothed[peak] - baseline

        threshold = baseline + max(
            threshold_fraction * peak_amplitude,
            noise_threshold * robust_sd,
        )

        local_signal = smoothed[search_start:search_stop]
        above_threshold = local_signal >= threshold

        # Bridge short gaps caused by fast oscillations
        above_threshold = binary_closing(
            above_threshold,
            structure=np.ones(gap_samples, dtype=bool),
        )

        local_peak = peak - search_start

        if not above_threshold[local_peak]:
            continue

        left = local_peak
        while left > 0 and above_threshold[left - 1]:
            left -= 1

        right = local_peak
        while right < len(above_threshold) - 1 and above_threshold[right + 1]:
            right += 1

        start_idx[i] = search_start + left
        stop_idx[i] = search_start + right

    return start_idx, stop_idx, smoothed


def _continuous_runs(ts, fs):
    """Sample-index ranges that do not cross gaps in the selected state."""
    breaks = np.flatnonzero(np.diff(ts) > 1.5 / fs) + 1
    return list(zip(np.r_[0, breaks], np.r_[breaks, len(ts)]))


def _load_ied_baseline_intervals(basepath):
    """Return annotated IED bounds, distinguishing missing annotations from zero IEDs."""
    from dentate_spikes.io import load_ied_events

    session = Path(basepath)
    has_file = any(session.glob("*IED.events.mat")) or any(
        session.glob("*interictal_spikes_offline.events.mat")
    )
    if not has_file:
        warnings.warn(
            f"No IED annotation file in {basepath}; rolling MAD baseline cannot "
            "exclude unannotated IEDs.",
            RuntimeWarning,
            stacklevel=2,
        )
        return np.empty((0, 2), dtype=float)
    events = load_ied_events(basepath, manual_events=True)
    if events.empty:
        return np.empty((0, 2), dtype=float)
    return events[["start", "stop"]].dropna().to_numpy(dtype=float)


def _rolling_mad_zscore(signal, ts, fs, ied_intervals, window_s, step_s, ied_padding_s):
    """Normalize each continuous low-EMG bout with an IED-free rolling baseline.

    The baseline is estimated at ``step_s`` anchors using approximately 125 Hz
    of samples, then interpolated to every sample. IED padding affects only the
    baseline, never which samples are searched for peaks.
    """
    signal = np.asarray(signal, dtype=float)
    ts = np.asarray(ts, dtype=float)
    if signal.ndim != 2 or signal.shape[1] != len(ts):
        raise ValueError("signal must be channels x time and match ts")
    if window_s <= 0 or step_s <= 0 or ied_padding_s < 0:
        raise ValueError(
            "rolling window and step must be positive; IED padding cannot be negative"
        )
    intervals = np.asarray(ied_intervals, dtype=float).reshape(-1, 2)
    if np.any(~np.isfinite(intervals)) or np.any(intervals[:, 1] < intervals[:, 0]):
        raise ValueError("IED intervals must have finite, ordered start and stop times")

    exclude = np.zeros(len(ts), dtype=bool)
    for start, stop in intervals:
        left = np.searchsorted(ts, start - ied_padding_s)
        right = np.searchsorted(ts, stop + ied_padding_s, side="right")
        exclude[left:right] = True

    zscore = np.full(signal.shape, np.nan, dtype=float)
    stride = max(1, int(round(fs / 125)))
    min_clean = max(2, int(np.ceil(min(2.0, window_s / 2) * fs / stride)))
    valid_runs = []
    skipped = 0
    for run_start, run_stop in _continuous_runs(ts, fs):
        run_ts = ts[run_start:run_stop]
        run_signal = signal[:, run_start:run_stop]
        run_clean = ~exclude[run_start:run_stop]
        if len(run_ts) < min_clean:
            skipped += 1
            continue
        anchors = np.arange(run_ts[0], run_ts[-1], step_s)
        anchors = np.r_[anchors, run_ts[-1]]
        centers = np.full((len(anchors), signal.shape[0]), np.nan)
        scales = np.full_like(centers, np.nan)
        for anchor_index, anchor in enumerate(anchors):
            left = np.searchsorted(run_ts, anchor - window_s / 2)
            right = np.searchsorted(run_ts, anchor + window_s / 2, side="right")
            samples = run_signal[:, left:right:stride]
            usable = run_clean[left:right:stride] & np.all(np.isfinite(samples), axis=0)
            samples = samples[:, usable]
            if samples.shape[1] < min_clean:
                continue
            center = np.median(samples, axis=1)
            scale = 1.4826 * np.median(np.abs(samples - center[:, None]), axis=1)
            if np.all(np.isfinite(scale)) and np.all(scale > 0):
                centers[anchor_index] = center
                scales[anchor_index] = scale
        valid = np.all(np.isfinite(scales), axis=1)
        if not np.any(valid):
            skipped += 1
            continue
        for channel in range(signal.shape[0]):
            center = np.interp(run_ts, anchors[valid], centers[valid, channel])
            scale = np.interp(run_ts, anchors[valid], scales[valid, channel])
            zscore[channel, run_start:run_stop] = (run_signal[channel] - center) / scale
        valid_runs.append((run_start, run_stop))
    if not valid_runs:
        raise ValueError("No low-EMG bout has enough IED-free samples for rolling MAD")
    if skipped:
        warnings.warn(
            f"Skipped {skipped} low-EMG bouts without enough clean data for rolling MAD.",
            RuntimeWarning,
            stacklevel=2,
        )
    return zscore, valid_runs


def _detect_normalized_peaks(
    normed_sig,
    filtered_sig,
    ts,
    fs,
    threshold,
    noise_tol,
    runs,
    detection_layer="hilar",
):
    """Apply the existing peak-width and noise-channel rules within each run."""
    if detection_layer not in {"hilar", "molecular"}:
        raise ValueError("detection_layer must be 'hilar' or 'molecular'")
    empty_properties = find_peaks(
        np.empty(0), height=threshold, width=(0.005 * fs, 0.050 * fs)
    )[1]
    property_parts = {key: [] for key in empty_properties}
    peak_parts = []
    bound_parts = []
    for start, stop in runs:
        segment = normed_sig[:, start:stop]
        detection_signal = (
            np.abs(segment[0]) if detection_layer == "molecular" else segment[0]
        )
        peaks, properties = find_peaks(
            detection_signal, height=threshold, width=(0.005 * fs, 0.050 * fs)
        )
        if not len(peaks):
            continue
        keep = np.ones(len(peaks), dtype=bool)
        if segment.shape[0] > 1:
            noise_peaks, _ = find_peaks(np.abs(segment[1]), height=threshold)
            keep = reject_near_noise(peaks, noise_peaks, fs, tol=noise_tol)
        sample_axis = np.arange(stop - start)
        segment_ts = ts[start:stop]
        left_times = np.interp(properties["left_ips"], sample_axis, segment_ts)
        right_times = np.interp(properties["right_ips"], sample_axis, segment_ts)
        keep &= (right_times - left_times) <= 0.060
        peak_parts.append(peaks[keep] + start)
        bound_parts.append(np.column_stack((left_times[keep], right_times[keep])))
        for key, values in properties.items():
            values = np.asarray(values)[keep].copy()
            if key in {"left_ips", "right_ips", "left_bases", "right_bases"}:
                values += start
            property_parts[key].append(values)

    peak_indices = np.concatenate(peak_parts) if peak_parts else np.empty(0, dtype=int)
    result = {
        key: np.concatenate(parts) if parts else np.asarray(empty_properties[key])
        for key, parts in property_parts.items()
    }
    result["bounds"] = np.concatenate(bound_parts) if bound_parts else np.empty((0, 2))
    result["duration"] = result["bounds"][:, 1] - result["bounds"][:, 0]
    result["filtered_peak_voltage"] = filtered_sig[0, peak_indices]
    return ts[peak_indices], result


def find_event_peaks(
    basepath,
    detection_channel,
    noise_channel,
    f_range=(5, 50),
    threshold=3,
    noise_tol=0.004,
    threshold_method="global_sd",
    rolling_window_s=10.0,
    rolling_step_s=0.5,
    ied_padding_s=0.1,
    ied_intervals=None,
    detection_layer="hilar",
    *,
    noise_events="auto",
    noise_baseline_padding_s=None,
):
    """Detect peaks with global SD or an annotation-masked rolling MAD baseline.

    noise_events controls only baseline masking here. Use main for peak exclusions.

    ``ied_intervals`` may be supplied as start/stop pairs; otherwise rolling
    mode reads this session's IED annotations. Missing annotations warn and
    leave the rolling baseline unmasked. The IED mask never removes candidates.

    ``detection_layer="hilar"`` (default) detects positive normalized peaks.
    Use ``"molecular"`` with a molecular ``detection_channel`` to detect both
    negative DS2 and positive DS1 deflections using absolute normalized peaks.
    Peak heights are magnitudes in molecular mode; ``filtered_peak_voltage``
    retains the original sign. Noise rejection and width rules are unchanged.
    """
    if noise_baseline_padding_s is not None:
        ied_padding_s = noise_baseline_padding_s
    if ied_intervals is not None and not (
        isinstance(noise_events, str) and noise_events == "auto"
    ):
        raise ValueError("Specify noise_events or ied_intervals, not both.")
    if threshold_method not in {"global_sd", "rolling_mad"}:
        raise ValueError("threshold_method must be 'global_sd' or 'rolling_mad'")
    if detection_layer not in {"hilar", "molecular"}:
        raise ValueError("detection_layer must be 'hilar' or 'molecular'")
    detection_channel = int(np.asarray(detection_channel).reshape(-1)[0])
    channels = [detection_channel]
    if noise_channel is not None:
        channels.append(int(np.asarray(noise_channel).reshape(-1)[0]))

    lfp, ts, fs = process_lfp(basepath)
    if any(c < 0 or c >= lfp.shape[1] for c in channels):
        raise ValueError(
            f"Expected channel IDs between 0 and {lfp.shape[1] - 1}. Got {channels}"
        )
    _, _, low_emg_epoch = loading.load_emg(basepath)
    state_idx = in_intervals(ts, low_emg_epoch.data)
    median_filt_sig = apply_median_filter(lfp, selected_channels=channels)
    lfp_segment = median_filt_sig[state_idx, :]
    ts = ts[state_idx]
    if not len(ts):
        raise ValueError("No low-EMG samples available for peak detection")
    sig_filt = np.atleast_2d(filter_signal(lfp_segment.T, fs, "bandpass", f_range))

    if threshold_method == "global_sd":
        # Preserve the original session-wide mean/SD normalization.
        normed_sig = (sig_filt - np.nanmean(sig_filt, axis=1)[:, None]) / np.nanstd(
            sig_filt, axis=1
        )[:, None]
        runs = [(0, len(ts))]
    else:
        if ied_intervals is None:
            table, _ = selection.annotated_events(
                basepath, noise_events, load_ied_events
            )
            intervals = table[["start", "stop"]].to_numpy(dtype=float)
        else:
            intervals = ied_intervals
        normed_sig, runs = _rolling_mad_zscore(
            sig_filt,
            ts,
            fs,
            intervals,
            rolling_window_s,
            rolling_step_s,
            ied_padding_s,
        )

    peaks, properties = _detect_normalized_peaks(
        normed_sig,
        sig_filt,
        ts,
        fs,
        threshold,
        noise_tol,
        runs,
        detection_layer=detection_layer,
    )
    return peaks, properties, fs


def apply_median_filter(
    lfp: np.ndarray, selected_channels: list, chunk_size: int = 2_000_000
):
    median_filt_sig = np.empty((lfp.shape[0], len(selected_channels)), dtype=lfp.dtype)
    for start in range(0, lfp.shape[0], chunk_size):
        stop = min(start + chunk_size, lfp.shape[0])

        block = lfp[start:stop, :]  # shape: time x channels

        median_time = np.median(block, axis=1)

        median_filt_sig[start:stop, :] = (
            block[:, selected_channels] - median_time[:, None]
        )

    return median_filt_sig


def get_mapped_channels(
    basepath: str,
    roi: str | list[str] | tuple[str, ...] = "CA1slm|DG|Dg|Dentate",
    *,
    shank: int | None = None,
    detection_channel=None,
    hilar_channel=None,
    bad_channels=None,
    use_channel_tags=True,
    csd_layout="legacy",
    max_hilar_channels=4,
) -> pd.DataFrame:
    """Return mapped non-bad ROI channels from the best available shank.

    Shanks are ranked first by how many distinct requested ROI patterns they
    contain and then by their usable ROI-channel count. Thus, for requested
    ROIs ``("CA1slm", "DGmol", "DGg", "DGhil")``, a shank containing
    three ROI types is chosen over a shank with more channels from only two
    ROI types. CellExplorer ``Bad`` channel tags are one-based and converted
    to zero-based physical IDs before scoring.

    Parameters
    ----------
    basepath : str
        CellExplorer-style session directory.
    roi : str or sequence of str, optional
        Pipe-delimited regular-expression patterns or a sequence of patterns
        defining the requested anatomical ROIs.
    shank : int or None, optional
        Explicit probe shank to use. When ``None``, choose the shank with the
        greatest requested ROI coverage, then the greatest usable ROI count.

    Returns
    -------
    pandas.DataFrame
        Non-bad mapped ROI channels on one shank, depth ordered by the shared
        monotonic-channel routine. ``channels`` are zero-based physical IDs.
    """
    # load the probe metadata (coordinates, shank, region, channels)
    probe_metadata = get_probe_metadata(basepath)
    tags = selection.channel_tags(basepath, use_channel_tags)
    bad_channels = set(selection.channels(bad_channels, "bad_channels")) | set(
        selection.tagged(tags, "Bad")
    )
    if not bad_channels.issubset(probe_metadata.channels):
        raise ValueError("bad_channels contains unknown channel IDs")
    if hilar_channel is None and csd_layout in ("above_hilar", "through_hilar"):
        hilar_channel = _resolve_channel(None, tags, "Hil", "hilar_channel")
    for channel in (detection_channel, hilar_channel):
        if channel is None:
            continue
        channel = _resolve_channel(channel, {}, "", "channel")
        rows = probe_metadata.loc[probe_metadata.channels == channel]
        if len(rows) != 1 or channel in bad_channels:
            raise ValueError(f"Expected one usable probe contact for channel {channel}")
        if shank is not None and shank != rows.shank.item():
            raise ValueError(
                "Detection channel, hilar anchor and CSD must use the same shank"
            )
        shank = rows.shank.item()
    if detection_channel is not None:
        probe_metadata.attrs["detection_region"] = str(
            probe_metadata.loc[
                probe_metadata.channels == detection_channel, "region"
            ].item()
        )
    if isinstance(roi, str):
        roi_patterns = roi.split("|")
    else:
        roi_patterns = list(roi)
    unique_roi_patterns: list[str] = []
    seen_patterns: set[str] = set()
    for roi_pattern in roi_patterns:
        if not isinstance(roi_pattern, str) or not roi_pattern.strip():
            continue
        roi_pattern = roi_pattern.strip()
        normalized_pattern = roi_pattern.casefold()
        if normalized_pattern not in seen_patterns:
            unique_roi_patterns.append(roi_pattern)
            seen_patterns.add(normalized_pattern)
    roi_patterns = unique_roi_patterns
    if not roi_patterns:
        raise ValueError("roi must contain at least one non-empty pattern.")
    region_series = probe_metadata["region"].fillna("").astype(str)
    roi_matches = pd.Series(False, index=probe_metadata.index)
    for roi_pattern in roi_patterns:
        roi_matches |= region_series.str.contains(
            roi_pattern,
            case=False,
            regex=True,
        )
    usable_roi_matches = roi_matches & ~probe_metadata["channels"].isin(bad_channels)

    shank_ids = probe_metadata["shank"].unique()
    if shank is not None:
        shank_ids = np.asarray([shank])
    shank_scores: list[tuple[int, int]] = []
    for shank_id in shank_ids:
        usable_on_shank = usable_roi_matches & (probe_metadata["shank"] == shank_id)
        roi_coverage = sum(
            bool(
                (
                    usable_on_shank
                    & region_series.str.contains(
                        roi_pattern,
                        case=False,
                        regex=True,
                    )
                ).any()
            )
            for roi_pattern in roi_patterns
        )
        shank_scores.append((roi_coverage, int(usable_on_shank.sum())))
    if not shank_scores or max(shank_scores) == (0, 0):
        raise ValueError("No non-bad channels matched the requested ROI.")
    best_shank = shank_ids[max(range(len(shank_scores)), key=shank_scores.__getitem__)]

    # Keep only usable ROI channels on the selected shank.
    idx = (probe_metadata.shank == best_shank) & usable_roi_matches

    # restrict probe metadata to the best shank and region of interest
    probe_metadata = probe_metadata.loc[idx]

    mapped = selection.select_layout(
        probe_metadata, csd_layout, hilar_channel, max_hilar_channels
    )
    if csd_layout == "legacy":
        mapped = get_monotonic_channels(mapped)
    return mapped


def get_peak_window(basepath, peaks, shank, chan_map=None, window=(-0.025, 0.025)):
    """Extract windows on a regular timebase relative to the first LFP sample."""
    lfp = loading.LFPLoader(basepath=basepath, ext="lfp")
    if chan_map is None or len(chan_map) == 0:
        chan_map = lfp.shank_to_channel[shank]
    signal = lfp.lfp
    if len(signal.support.data) != 1:
        raise ValueError("Fast window extraction needs one continuous LFP epoch.")
    return event_triggered_average_fast(
        signal=signal.data[chan_map, :],
        events=np.asarray(peaks) - signal.abscissa_vals[0],
        sampling_rate=signal.fs,
        window=window,
        return_average=False,
    )


def plot_channel_map(
    basepath,
    *,
    detection_layer="hilar",
    detection_channel=None,
    hilar_channel=None,
    molecular_channels=None,
    bad_channels=None,
    noise_channel=None,
    reject_noise=True,
    use_channel_tags=True,
    csd_layout="legacy",
    max_hilar_channels=4,
    shank=None,
    roi="CA1slm|DG|Dg|Dentate",
):
    """Plot every contact on the classification shank at the recorded x/y position."""
    import matplotlib.pyplot as plt

    tags = selection.channel_tags(basepath, use_channel_tags)
    active = {"hilar": "Hil", "molecular": "Mol"}[detection_layer]
    bad = set(selection.channels(bad_channels, "bad_channels")) | set(
        selection.tagged(tags, "Bad")
    )
    roles = {}
    for tag, override in (
        ("Hil", hilar_channel),
        ("Mol", None),
        ("RippleNoise", noise_channel),
    ):
        if tag == "RippleNoise" and not reject_noise:
            continue
        if tag == active:
            override = detection_channel if detection_channel is not None else override
        ids = (
            selection.tagged(tags, tag)
            if override is None
            else selection.channels(override, tag)
        )
        for ch in ids:
            roles.setdefault(ch, []).append(tag)
    chosen = [i for i, names in roles.items() if active in names]
    channel = chosen[0] if len(chosen) == 1 else None
    if detection_layer == "hilar":
        hilar_channel = channel
    mapped = get_mapped_channels(
        basepath,
        roi=roi,
        shank=shank,
        detection_channel=channel,
        hilar_channel=hilar_channel,
        bad_channels=sorted(bad),
        use_channel_tags=use_channel_tags,
        csd_layout=csd_layout,
        max_hilar_channels=max_hilar_channels,
    )
    if mapped.empty:
        raise ValueError("No contacts in this CSD layout")
    if channel is not None:
        selection.warn_layer(mapped, channel, detection_layer)
    else:
        warnings.warn("Choose one detection_channel and rerun the map", RuntimeWarning)
    probe = get_probe_metadata(basepath)
    probe = probe.loc[probe.shank == mapped.shank.iloc[0]]
    selected = set(mapped.channels)
    for ch, names in roles.items():
        if ch not in probe.channels.values:
            print(f"Ch {ch} ({', '.join(names)}) is outside this shank.")
        elif ch != channel and ("Hil" in names or "Mol" in names):
            region = str(probe.loc[probe.channels == ch, "region"].iloc[0])
            if ("Mol" in names and "mol" not in region.lower()) or (
                "Hil" in names and "hil" not in region.lower()
            ):
                warnings.warn(
                    f"Channel {ch} ({', '.join(names)}) is labeled {region}. Check the probe map.",
                    RuntimeWarning,
                )
    mol = set(selection.channels(molecular_channels, "molecular_channels"))
    if mol - selected:
        raise ValueError(f"Molecular contacts outside layout: {sorted(mol - selected)}")
    fig, ax = plt.subplots(figsize=(7, max(5, 0.24 * len(probe))))
    center = float(probe.x.mean())
    for row in probe.itertuples():
        ch = row.channels
        names = roles.get(ch, [])
        color = (
            "#b45512"
            if ch in bad
            else "red"
            if {"Hil", "Mol"}.intersection(names)
            else "#1e506b"
            if ch in selected
            else "#858585"
        )
        marker = "x" if ch in bad else "o"
        style = (
            {}
            if ch in selected or ch in bad
            else {"facecolors": "none", "edgecolors": color}
        )
        ax.scatter(row.x, row.y, s=32, marker=marker, **(style or {"color": color}))
        left = row.x < center
        parts = [f"Ch {ch}", str(row.region), *names]
        if ch in mol:
            parts.append("sink")
        if ch in bad:
            parts.append("bad")
        ax.annotate(
            "  ".join(parts),
            (row.x, row.y),
            xytext=(-7 if left else 7, 0),
            textcoords="offset points",
            ha="right" if left else "left",
            va="center",
            color=color,
            fontsize=8,
            weight="bold" if active in names else "normal",
        )
    ax.set(
        xlabel="Probe x (µm)",
        ylabel="Probe y (µm)",
        title=f"Shank {mapped.shank.iloc[0]}   |   {csd_layout}   |   {len(mapped)} CSD contacts",
    )
    ax.set_aspect("equal", adjustable="datalim")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig, ax
