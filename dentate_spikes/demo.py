"""Synthetic normalized peaks. No external files or GUI are needed."""

import numpy as np
import pandas as pd

from .detection import _detect_normalized_peaks, _exclude_annotated_ied_peaks


def run():
    """Show how the reference and IED exclusions act on different candidates."""
    fs = 1000
    t = np.linspace(0, 2, 2 * fs, endpoint=False)

    def pulse(at):
        return 6 * np.exp(-0.5 * ((t - at) / 0.008) ** 2)

    signal = pulse(0.4) + pulse(1.0) + pulse(1.6)
    reference = -pulse(1.0)
    traces = np.vstack([signal, reference])
    ieds = pd.DataFrame({"start": [1.58], "stop": [1.62]})
    results = {}
    for n, mode in [(1, "without_reference"), (2, "with_reference")]:
        peaks, properties = _detect_normalized_peaks(
            traces[:n], traces[:n], t, fs, 3, 0.004, [(0, len(t))]
        )
        results[mode] = peaks
    kept, _, _ = _exclude_annotated_ied_peaks(peaks, properties, ieds)
    results["with_reference_and_ieds"] = kept
    return results


if __name__ == "__main__":
    for name, peaks in run().items():
        print(name, peaks)
