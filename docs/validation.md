# Validation protocol

The synthetic demo checks exclusion logic. The tests cover peak polarity, baseline masking, channel mapping, kernel reuse, annotation and export. Software tests cannot measure sensitivity to biological events.

For empirical validation, use independent reviewers and recordings from both epilepsy and control animals. Keep all recordings of an animal together when separating parameter tuning from evaluation. Document the source of epilepsy status. Genotype alone does not establish it.

1. Define the low-EMG exposure and the event types to score. Have reviewers mark peak times independently of detector output, including missed events. Resolve disagreements and record uncertain intervals.
2. Restrict both lists to identical reviewed intervals on the same clock. Compare candidate detection and final DS1/DS2 assignments separately. Prespecify a timing tolerance and report sensitivity to that choice.
3. Run the example below per session. Report counts, precision and recall by animal and group. Empty denominators are undefined. Also report false positives per reviewed hour. Examine performance near annotated IEDs separately, including events removed by the exclusion rule.
4. Compare the same sessions with and without reference rejection. A previously reviewed detector export is useful for regression checks but cannot reveal candidates missed by that detector.

```python
from dentate_spikes.validation import compare_peaks

# Illustrative tolerance and timestamps, in seconds
scores = compare_peaks([1.001, 2.0], [1.0, 3.0], tolerance_s=0.005)
print(scores)
```

No independent animal-level performance estimates are included in this release.
