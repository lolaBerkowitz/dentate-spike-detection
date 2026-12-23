"""Channel selection and annotated event controls shared by detection and review."""

from pathlib import Path
import warnings

import nelpy as nel
import numpy as np
import pandas as pd
from neuro_py.io import loading


def channels(values, name):
    """Validate zero-based overrides before converting to integer."""
    if values is None:
        return []
    a = np.asarray(values).reshape(-1)
    if not a.size:
        return []
    if (
        a.dtype.kind not in "iuf"
        or not np.isfinite(a).all()
        or (a < 0).any()
        or (a != np.floor(a)).any()
    ):
        raise ValueError(f"{name} must contain nonnegative integer channel IDs")
    return sorted(set(map(int, a)))


def tagged(tags, tag):
    entry = tags.get(tag)
    if isinstance(entry, dict):
        entry = entry.get("channels")
    ids = channels(entry, tag)
    if 0 in ids:
        raise ValueError(f"{tag} must contain one-based CellExplorer channel IDs")
    return [i - 1 for i in ids]


def channel_tags(basepath, enabled=True):
    if not isinstance(enabled, (bool, np.bool_)):
        raise TypeError("use_channel_tags must be True or False")
    if not enabled:
        return {}
    try:
        return loading.load_channel_tags(basepath) or {}
    except (FileNotFoundError, IndexError):
        return {}
    except KeyError as exc:
        if exc.args != ("channelTags",):
            raise
        return {}


def annotated_events(basepath, source, load_ied):
    """Return a start/stop table and the annotation source for provenance."""
    if source is True:
        source = "auto"
    if source is False or source is None:
        return pd.DataFrame(columns=["start", "stop"]), "off"
    if isinstance(source, str) and source == "auto":
        table = load_ied(basepath, manual_events=True, remove_flags=True)
        if not table.attrs.get("filename") and table.empty:
            warnings.warn(
                "No IED annotation file. Annotated event controls are inactive.",
                RuntimeWarning,
                stacklevel=3,
            )
            return pd.DataFrame(columns=["start", "stop"]), "unavailable"
        name = "IED"
    elif isinstance(source, nel.EpochArray):
        table = pd.DataFrame(
            [] if source.isempty else source.data, columns=["start", "stop"]
        )
        name = "intervals"
    elif isinstance(source, pd.DataFrame):
        table = source
        name = "intervals"
    else:
        names = [source] if isinstance(source, str) else source
        if (
            not isinstance(names, (tuple, list))
            or not names
            or not all(
                isinstance(n, str) and n.strip() and Path(n).name == n for n in names
            )
        ):
            raise ValueError(
                "noise_events must be False, 'auto', event names, an EpochArray or a DataFrame"
            )
        tables = []
        for n in dict.fromkeys(names):
            df = loading.load_events(
                basepath,
                epoch_name=n,
                load_pandas=True,
                exclude_flagged=True,
                manual_events=True,
            )
            if df is None:
                raise FileNotFoundError(
                    f"Missing requested {n}.events.mat in {basepath}"
                )
            tables.append(
                df[["starts", "stops"]].rename(
                    columns={"starts": "start", "stops": "stop"}
                )
            )
        table = pd.concat(tables, ignore_index=True)
        name = "+".join(dict.fromkeys(names))
    if not {"start", "stop"}.issubset(table):
        raise ValueError(
            "noise_events DataFrame needs start and stop columns in seconds"
        )
    table = table[["start", "stop"]].astype(float)
    if not np.isfinite(table.to_numpy()).all() or (table.stop < table.start).any():
        raise ValueError("Noise events require finite, ordered bounds")
    return table, name


def select_layout(frame, layout, anchor, limit):
    """Use descending physical y, independent of channel ID and table order."""
    if isinstance(limit, bool) or (
        limit is not None and (not isinstance(limit, (int, np.integer)) or limit < 0)
    ):
        raise ValueError("max_hilar_channels must be a nonnegative integer or None")
    if layout not in ("legacy", "upper", "above_hilar", "through_hilar", "both"):
        raise ValueError(
            "csd_layout must be legacy, upper, above_hilar, through_hilar or both"
        )
    if layout != "legacy":
        frame = frame.sort_values("y", ascending=False, kind="stable")
    hil = frame.region.str.contains("hil", case=False, na=False)
    if layout in ("above_hilar", "through_hilar"):
        at = frame.loc[frame.channels == anchor, "y"]
        if len(at) != 1:
            raise ValueError(
                "Provide one usable hilar_channel in the selected ROI for this layout"
            )
        keep = frame.y > at.item() if layout == "above_hilar" else frame.y >= at.item()
    else:
        keep = (
            ~hil | (hil.cumsum() <= limit)
            if limit is not None
            else pd.Series(True, index=frame.index)
        )
        if layout == "upper":
            if not hil.any():
                raise ValueError("The upper layout requires annotated hilar regions")
            keep &= hil | (frame.y > frame.loc[hil, "y"].max())
    result = frame.loc[keep].reset_index(drop=True)
    if layout != "legacy" and (
        result.y.duplicated().any() or not np.isfinite(result.y).all()
    ):
        raise ValueError(
            "CSD requires distinct, finite depths. Check coordinates and bad_channels."
        )
    return result


def review_layout(frame, events, basepath, tags_loader):
    """Use detection-time settings, with a fallback for pre-configuration pickles."""
    cfg = events.attrs.get("channel_selection", {})
    if "shank" in cfg:
        shank = cfg["shank"]
        bad = cfg["bad_channels"]
    else:
        try:
            tags = tags_loader(basepath) or {}
        except (FileNotFoundError, IndexError, KeyError):
            tags = {}
        bad = tagged(tags, "Bad")
        ids = tagged(tags, "Hil")
        if not ids and "detection_channel" in events:
            ids = events.detection_channel.dropna().unique()
        shanks = frame.loc[frame.channels.isin(ids), "shank"].dropna().unique()
        if len(shanks) != 1:
            raise ValueError(
                "Cannot resolve one probe shank. Supply the original detection results."
            )
        shank = shanks[0]
    out = frame.loc[(frame.shank == shank) & ~frame.channels.isin(bad)].copy()
    if out.empty:
        raise ValueError("No usable contacts on the selected shank")
    return out


def warn_layer(mapped, channel, layer):
    region = str(mapped.attrs.get("detection_region", ""))
    expected = ("hil",) if layer == "hilar" else ("dgmol", "molecular")
    if region and not any(x in region.lower() for x in expected):
        warnings.warn(
            f"Channel {channel} is labeled {region}, inconsistent with {layer} detection. Check the probe map.",
            RuntimeWarning,
            stacklevel=3,
        )
    if channel not in mapped.channels.values:
        warnings.warn(
            f"Channel {channel} is used for detection but outside the CSD layout.",
            RuntimeWarning,
            stacklevel=3,
        )
