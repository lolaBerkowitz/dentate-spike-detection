# Recording checklist

For a folder called `Mouse01_day1`, keep CellExplorer files in their original location with matching basenames. Loading uses neuro_py and nelpy.

| File | Required information |
| --- | --- |
| Mouse01_day1.xml | Channel count and LFP sample rate |
| Mouse01_day1.lfp | Synchronized multichannel LFP |
| Mouse01_day1.session.mat | Electrode groups, chanCoords.x and .y in µm, brain regions, channel tags |
| Mouse01_day1.EMGFromLFP.LFP.mat | EMG timestamps and values for selecting low-EMG samples |
| *IED.events.mat or *interictal_spikes_offline.events.mat | Optional IED timestamps and peaks in seconds on the recording clock |

Use one reviewed IED file. The loader prefers the IED suffix, respects flagged rows and includes manually added events. Empty annotations differ from a missing file. If no annotations are available, the detector warns and both IED controls are inactive.

## Channel selection

CellExplorer tags are one-based. Python channel arguments and plot labels are zero-based. For example, contact 13 in CellExplorer becomes `detection_channel=12`.

- **Hil** selects a hilar contact for positive peaks. Full-shank summaries and the GUI require the Hil tag to identify one shank even in molecular mode.
- **Mol** selects a molecular contact in molecular mode. The mapped CSD contacts must contain DGmol or molecular regions or a Mol-tagged contact, even if rapid-sink exclusion is off.
- **RippleNoise** should be far from the hippocampus, ideally a cortical contact or dedicated noise channel with little dentate activity. A missing or empty tag disables reference rejection with a warning. Multiple tagged contacts require an explicit choice. Review artifacts especially carefully without this control.
- **Bad** excludes contacts from CSD and full-shank review. Verify detection and reference electrodes separately.

For nonstandard names, supply channel overrides and an ROI pattern such as `roi="Dentate|DG|CA1slm"`. Review the selected shank and coordinates in the notebook. The detection channel does not select the CSD shank. One-dimensional CSD requires a usable depth sequence with distinct depths. Inspect the map before using a folded or multicolumn probe.

Use a continuous, regularly sampled LFP timebase. The loader’s first sample anchors window extraction. The fast event-window extraction assumes regular sampling. Do not interpret low EMG as a specific sleep stage. Long recordings can require substantial RAM. Start with a short, already prepared recording.
