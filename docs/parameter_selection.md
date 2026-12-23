# Parameters and quality checks

| Argument | Default | What to check |
| --- | --- | --- |
| detection_layer | hilar | Positive hilar peaks. Molecular mode uses both polarities and retains signed filtered voltage. |
| detection_channel | None | Resolves Hil or Mol. Use an explicit zero-based ID for an ambiguous tag. |
| noise_channel | None | Uses RippleNoise when present. A missing reference warns and disables this control. |
| reject_noise | True | Set False to bypass a tagged reference explicitly. The coincidence margin is 4 ms. |
| peak_thresh | 3 | Threshold in normalized units. Compare candidate counts and representative events before changing. |
| threshold_method | rolling_mad | global_sd uses a session-wide scale and skips baseline masking. Annotated peak exclusion still applies. |
| rolling_window_s / rolling_step_s | 10 / 0.5 | Inspect baseline stability across low-EMG bouts. |
| ied_padding_s / ied_exclusion_padding_s | 0.1 / 0.015 | Baseline and peak margins in seconds. Zero padding still excludes the annotated interval. |
| exclude_fast_sinks | True | Inspect valid and invalid sink measurements separately. |
| fast_sink_threshold_s / sink_search_window_s | 0.010 / 0.015 | Width cutoff and search half-window in seconds. |
| n_components | 4 | Maximum principal components considered. |
| plot_model | True | Set False for unattended batch processing. |

Record the selection criteria and settings before comparing groups. Inspect raw, IED-excluded, fast-sink-excluded and clustered counts. Compare counts only across equivalent reviewed exposure. Without a suitable reference, inspect candidate artifacts and assess sensitivity on recordings with known references.
