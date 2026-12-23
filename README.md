# Dentate spike detection

Detect candidate dentate spikes in laminar hippocampal LFP recordings, review their current source density (CSD) profiles and export labeled events to CellExplorer. Optional interictal epileptiform discharge (IED) annotations let you exclude known discharges during baseline estimation and candidate selection.

**Research software, pre-release.** The detector does not independently identify IEDs. Numeric clusters are specific to one session. A reviewer assigns DS1 and DS2. Independent validation against blinded manual labels in epilepsy and control recordings is pending.

## Start here

Use Python 3.11 and Git. Clone the repository and run the following commands from the checkout in a fresh virtual environment. The install fetches neuro_py, nelpy and kCSD from GitHub.

```sh
python -m pip install -e ".[gui,notebooks,test]"
python -m dentate_spikes.demo
python -m pytest -q
```

The demo injects three peaks into synthetic normalized traces. The noise reference removes the peak at 1.0 s. An annotated IED removes the peak at 1.6 s. The remaining peak is at 0.4 s. This exercises selection logic without a recording. Install with `python -m pip install -e .` for detection alone.

Open [one session](notebooks/01_single_session.ipynb) in Jupyter or VS Code using that environment. Start by changing only the recording folder. Steps 1–4 stay in memory. Step 5 launches a desktop Qt window and writes event files when you click **Apply Labels**. For a cohort use [batch detection](notebooks/02_batch_detection.ipynb).

## Minimal example

```python
from dentate_spikes import detection
from dentate_spikes.csd import plot_session_csd_summary
import matplotlib.pyplot as plt

events, ds = detection.main("/path/to/Mouse01_day1")
print(ds.attrs)
print(events.groupby("DS_label").size())
fig = plot_session_csd_summary(events)
plt.show()
```

The [recording checklist](docs/input_requirements.md) explains the LFP, EMG, geometry and channel tags. Inspect `ds.attrs["ied_annotation_available"]` and `ds.attrs["noise_rejection_enabled"]` before interpreting counts. Missing annotations and missing noise references have different consequences.

## Review and export

```python
from dentate_spikes.annotation import annotate_event_clusters
reviewed = annotate_event_clusters(
    event_metrics=events.copy(), ds=ds, save_output=True, overwrite=False
)
```

Review **every** dropdown. The starting selection is DS1. Assign DS2 only after reviewing the waveform and sink location. Use a valid MATLAB identifier such as Artifact for another class. Each distinct label produces one file in the recording folder. For example, two clusters assigned DS2 share `Mouse01_day1.DS2.events.mat`. No DS2 assignment means no DS2 file. Flagged events retain their timestamps and one-based indices. Closing without applying cancels the export. Existing files block export by default. Set `save_output=False` for a practice review.

## Methods and limitations

- [How detection and clustering work](docs/methodology.md)
- [Parameters and quality checks](docs/parameter_selection.md)
- [Validation protocol](docs/validation.md)

Extracted from the dentate_spike_AD research project by Laura Berkowitz and contributors. The detector credits Laura Berkowitz and Shuwen Ding. See [LICENSE](LICENSE) and the [original methodological reference](https://doi.org/10.1038/s41586-024-07192-8).
