# Dentate spike detection

Detect candidate dentate spikes in laminar hippocampal LFP recordings, review their current source density (CSD) profiles and export labeled events to CellExplorer event files. Optional input let you exclude known confounding events, such as inter-ictal epileptiform (IED) acitvity or opto-stim artifacts,  during baseline estimation and candidate selection.

**Research software, pre-release.** The detector does not independently identify IEDs. Numeric clusters are specific to one session. A reviewer assigns DS1 and DS2. Independent validation against blinded manual labels in epilepsy and control recordings is pending.

[Preview the notebook figures](#what-the-notebook-shows)

## Start here

Use Python 3.11 and Git. Clone the repository and run the following commands from the checkout in a fresh virtual environment. The install fetches neuro_py, nelpy and kCSD from GitHub.

```sh
python -m pip install -e ".[gui,notebooks,test]"
python -m dentate_spikes.demo
python -m pytest -q
```

The demo injects three peaks into synthetic normalized traces. The noise reference removes the peak at 1.0 s. An annotated IED removes the peak at 1.6 s. The remaining peak is at 0.4 s. This exercises selection logic without a recording. Install with `python -m pip install -e .` for detection alone.

Open the [single-session notebook](notebooks/01_single_session.ipynb) and set `basepath` to the folder containing your CellExplorer session files. Steps 1–4 stay in memory. Step 5 launches a desktop Qt window and writes event files when you click **Apply Labels**. For a cohort use [batch detection](notebooks/02_batch_detection.ipynb).

**VS Code** Open the repository folder and select the kernel in the upper-right corner of the notebook. If your environment is missing from the short list, choose **Select Another Kernel** > **Python Environments** and select the environment where you installed the detector. A project environment may appear as `.venv`.

## What the notebook shows

These examples follow one recording through the [single-session notebook](notebooks/01_single_session.ipynb). We selected hilar channel 54 manually, used the `legacy` CSD layout and disabled both the noise reference and annotated event exclusions.

### 1. Check the detection channel

The red contact is the detection channel. Blue contacts contribute to the CSD used for clustering. Open circles show other mapped contacts. Here, channel 54 supplies the peak times even though it falls outside the CSD selection.

<details>
<summary>View the full probe map with channel numbers and anatomical labels</summary>

<img src="docs/images/contacts.png" width="420" alt="Staggered contacts on shank 0 with hilar channel 54 in red and 40 CSD contacts in blue">

</details>

### 2. Check which candidates survived

Of 18,161 peaks, 3,580 were excluded for fast sinks. The remaining 14,581 candidates formed six clusters. Gray segments show events without a valid sink width. Check the timeline for changes in peak voltage across the recording.

![Candidate counts, cluster sizes, peak amplitudes, sink widths and voltage over time](docs/images/quality.png)

### 3. Compare the clusters

Each column shows one cluster aligned to the detection peak at 0 s. Black traces show the mean LFP at each contact. The color map shows CSD. Compare the depth and timing of the blue sinks across columns. Check each color scale before comparing magnitudes.

![Six full-shank LFP and CSD profiles with distinct sink depths and individual color scales](docs/images/clusters.png)

### 4. Review labels before export

The review window lets you inspect outliers and assign a label to each cluster. Counts can differ from the summary above because the review averages exclude outliers by default. The DS1 dropdowns show the initial settings. Use `save_output=False` to practice without writing event files.

![Cluster labeling window with outlier controls and a label selector for each cluster](docs/images/review.png)

## Minimal example

```python
from dentate_spikes import detection
from dentate_spikes.csd import plot_session_csd_summary
import matplotlib.pyplot as plt

basepath = "/path/to/Mouse01_day1"
events, ds = detection.main(basepath)
print(ds.attrs)
print(events.groupby("DS_label").size())
fig = plot_session_csd_summary(events)
plt.show()
```

The [recording checklist](docs/input_requirements.md) explains the LFP, EMG, geometry and channel tags. Inspect `ds.attrs["ied_annotation_available"]` and `ds.attrs["noise_rejection_enabled"]` before interpreting counts. Missing annotations and missing noise references have different consequences.

## Manual channels and annotated noise events

All channel arguments use zero-based Python indices. This example uses illustrative contacts. Check them against your own probe map.

```python
from dentate_spikes import detection
import matplotlib.pyplot as plt

channels = dict(
    use_channel_tags=False,
    detection_channel=12,
    bad_channels=[2, 5],
    reject_noise=False,
    csd_layout="through_hilar",
)
detection.plot_channel_map(basepath, **channels)
plt.show()
events, ds = detection.main(basepath, **channels, noise_events=False)
```

Full-shank plots and review use the shank and bad contacts recorded during detection. Keep the returned DataFrame and dataset together. A detection contact can lie outside the classification span. Filled markers contribute to CSD. Open markers do not. Crosses mark bad contacts.

| Setting | Behavior |
| --- | --- |
| `noise_events=False` | Skip loading annotations, rolling baseline masking and annotated peak exclusions |
| `noise_events="auto"` (default) | Look for IED files and warn if absent |
| `noise_events="optoStim"` | Read `<session>.optoStim.events.mat` using the matching structure name |
| `noise_events=["IED", "optoStim"]` | Use both sources. Overlapping intervals count each excluded peak once |
| `noise_events=intervals` | Accept a nelpy EpochArray or a DataFrame with start and stop in recording seconds |

Explicit names must exist. For stimulation stored in a manipulation file, pass the corresponding loaded EpochArray. Set `noise_baseline_padding_s` and `noise_exclusion_padding_s` independently. Their defaults are 100 ms and 15 ms on each side. Zero padding keeps the underlying intervals active. Only the rolling baseline uses baseline masking. The independent `reject_noise` setting controls coincidence with a noise electrode.

Check `ds.attrs["noise_event_source"]`, `n_noise_events`, `n_noise_excluded` and `noise_rejection_enabled`. The source distinguishes an explicit off setting from unavailable annotations. Use a new output version when rerunning old sessions.

See [layout options and defaults](docs/parameter_selection.md#choosing-a-classification-span).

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
