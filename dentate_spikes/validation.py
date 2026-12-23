"""Compare peak times from the same independently reviewed recording interval."""

import numpy as np


def compare_peaks(predicted, reference, *, tolerance_s):
    """Match sorted peaks one-to-one within a specified tolerance in seconds.

    Maximizes the number of pairs. Empty denominators return NaN. Restrict both
    inputs to the same reviewed exposure and event type before calling.
    """
    if not np.isfinite(tolerance_s) or tolerance_s < 0:
        raise ValueError("tolerance_s must be finite and nonnegative")
    a, b = (np.asarray(x, dtype=float) for x in (predicted, reference))
    if any(x.ndim != 1 or not np.isfinite(x).all() for x in (a, b)):
        raise ValueError("Use finite, one-dimensional peak times in seconds")
    a, b = np.sort(a), np.sort(b)
    i = j = matched = 0
    while i < len(a) and j < len(b):
        if a[i] < b[j] - tolerance_s:
            i += 1
        elif a[i] > b[j] + tolerance_s:
            j += 1
        else:
            matched += 1
            i += 1
            j += 1
    return dict(
        matched=matched,
        extra=len(a) - matched,
        missed=len(b) - matched,
        precision=matched / len(a) if len(a) else np.nan,
        recall=matched / len(b) if len(b) else np.nan,
    )
