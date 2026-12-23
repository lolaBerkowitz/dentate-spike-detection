import glob
import os
from collections.abc import Mapping

import nelpy as nel
import neuro_py as npy
import numpy as np
import pandas as pd


DS_SINK_FEATURES = ("sink_peak", "sink_depth", "sink_duration", "sink_peak_lag")


def _load_event_dataframe(
    filename: str, manual_events: bool, remove_flags: bool
) -> pd.DataFrame:
    """Read the common DS/IED fields and apply the shared event conventions."""
    data = npy.io.load_mat(filename)
    # MATLAB can save numeric metadata (e.g. __function_workspace__) after
    # the event struct, so variable order does not identify the events.
    candidates = {
        name: value
        for name, value in data.items()
        if not name.startswith("__")
        and isinstance(value, Mapping)
        and {"timestamps", "peaks"}.issubset(value)
    }
    if len(candidates) != 1:
        raise ValueError(
            f"{filename}: expected one event struct containing timestamps and peaks; "
            f"found {list(candidates)} among MAT variables {list(data)}."
        )
    event = next(iter(candidates.values()))
    timestamps = np.asarray(event["timestamps"]).reshape(-1, 2)
    peaks = np.asarray(event["peaks"]).reshape(-1)
    if not np.isfinite(peaks).all() or not np.isfinite(timestamps).all():
        raise ValueError(f"Nonfinite event times in {filename}.")
    if (timestamps[:, 1] < timestamps[:, 0]).any():
        raise ValueError(f"Negative event durations in {filename}.")
    df = pd.DataFrame(
        {
            "start": timestamps[:, 0],
            "stop": timestamps[:, 1],
            "center": peaks,
            "peaks": peaks,
            "duration": timestamps[:, 1] - timestamps[:, 0],
        }
    )
    amplitudes = event.get("amplitudes", event.get("amplitude"))
    if amplitudes is not None:
        df["amplitude"] = np.asarray(amplitudes).reshape(-1)
    for feature in DS_SINK_FEATURES:
        if feature in event:
            values = np.asarray(event[feature]).reshape(-1)
            if values.size != len(df):
                raise ValueError(
                    f"{feature} must have one value per event in {filename}."
                )
            df[feature] = values

    flags = np.asarray(event.get("flagged", [])).reshape(-1)
    if (
        not np.isfinite(flags).all()
        or (flags != np.floor(flags)).any()
        or ((flags < 1) | (flags > len(df))).any()
    ):
        raise ValueError(f"Invalid one-based flagged indices in {filename}.")
    df["true_detect"] = ~df.index.isin(flags - 1)
    if remove_flags:
        df = df.loc[df["true_detect"]].reset_index(drop=True)

    added = np.asarray(event.get("added", [])).reshape(-1)
    if manual_events and added.size:
        df = npy.io.add_manual_events(df, added)
    df.attrs.update(
        filename=filename,
        n_manually_added=added.size,
        amplitude_units=event.get("amplitudeUnits", "unknown"),
    )
    return df


def load_ied_events(
    basepath: str,
    manual_events: bool = True,
    return_epoch_array: bool = False,
    filename: str | None = None,
    remove_flags: bool = True,
) -> pd.DataFrame | nel.EpochArray:
    """Load IED events using the project's CellExplorer conventions.

    Parameters
    ----------
    basepath : str
        Session directory containing an IED event file.
    manual_events : bool, optional
        Add manually annotated peaks using the mean detector-event duration.
        Defaults to True.
    return_epoch_array : bool, optional
        Return a nelpy EpochArray instead of a DataFrame. Defaults to False.
    filename : str or None, optional
        Filename or glob pattern within the session directory. By default,
        search for ``*IED.events.mat`` then
        ``*interictal_spikes_offline.events.mat``.
    remove_flags : bool, optional
        Remove events flagged by their one-based MATLAB indices. Defaults to
        True. Set False to retain them with ``true_detect=False``.

    Returns
    -------
    pandas.DataFrame or nelpy.EpochArray
        Event start, stop, center, peaks, and duration in seconds; optional
        amplitude and a ``true_detect`` mask. DataFrame attributes record the
        filename, manually added event count, and amplitude units. Return an
        empty DataFrame if no file is found.

    Notes
    -----
    Empty and singleton event arrays are reshaped by the shared DS/IED reader.
    Legacy and MATLAB v7.3 decoding uses ``neuro_py.io.load_mat``.
    """

    patterns = (
        [filename]
        if filename is not None
        else ["*IED.events.mat", "*interictal_spikes_offline.events.mat"]
    )
    matches = [
        match
        for pattern in patterns
        for match in glob.glob(os.path.join(basepath, pattern))
    ]
    if not matches:
        return pd.DataFrame()
    df = _load_event_dataframe(matches[0], manual_events, remove_flags)

    if return_epoch_array:
        return nel.EpochArray(df[["start", "stop"]].to_numpy(), label="ied")

    return df
