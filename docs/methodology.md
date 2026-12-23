# How detection and clustering work

![Graphical abstract showing peak detection, molecular sink measurement, CSD clustering and manual labeling](images/workflow.svg)

[Open the full-size diagram](images/workflow.svg)

The diagram illustrates the default workflow. The three groups are examples. The detector selects the number of clusters for each session, and a reviewer decides which groups to label DS1 or DS2.

## From LFP to reviewed events

1. The detector uses low-EMG samples and subtracts the median across recording channels at each sample. It filters the selected traces at 5–50 Hz. Filtering operates on concatenated low-EMG samples. The default rolling baseline and peak search split continuous bouts. Inspect transitions for filter artifacts.
2. Estimate a rolling median and MAD-based scale. For annotated noise events such as IEDs or stimulation, mask each interval plus 100 ms on either side when estimating this baseline. Bouts without adequate clean samples may be skipped.
3. Detect positive hilar peaks or absolute molecular deflections. Apply peak width and artifact checks. With a noise reference, reject candidates near suprathreshold reference peaks of either sign. Remove peaks in annotated intervals expanded by 15 ms on each side. The two margins serve different purposes.
4. Use the detection shank. When previewing without a contact, rank shanks by anatomical coverage then usable contact count. The inherited mapping keeps up to four hilar contacts and applies a spacing filter. A missing contact in this plot need not be tagged Bad. Examine the full-shank plot for comparison.
5. Extract ±25 ms of LFP per candidate. Estimate a shared kernel CSD operator using the average event. Measure molecular sink width at half maximum. Reject only valid widths strictly shorter than 10 ms by default.
6. Average CSD over ±2.4 ms. Select principal component count and Gaussian mixture size using five-fold cross-validation of CSD profiles. The search considers two to six clusters subject to training sample size. At least five retained events are needed and small samples can produce unstable groups.
7. Review the full selected shank. The ±150 ms summary recomputes CSD from each cluster's mean LFP across non-bad contacts. Read each panel's colorbar separately. Inspect the layer map and waveforms before assigning labels.

## Outputs

`events.iloc[i]` corresponds to `ds.isel(event=i)`. Peak, start and stop are recording seconds. The lag coordinate is relative to the peak. The CSD grid and channel depths are in µm. The dataset includes LFP windows, CSD, PCA scores and reconstructed profiles. Keep the original row order for annotation. The returned reviewed table retains the original numeric cluster in `cluster`.

The batch notebook writes versioned pickle results outside the source tree. Only open trusted pickles. The GUI writes separate CellExplorer event files for human labels. Noise channel metadata is NaN when rejection is disabled.
