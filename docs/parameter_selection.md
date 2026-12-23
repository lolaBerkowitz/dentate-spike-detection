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

## Choosing a classification span

The detector finds peaks on one contact before measuring molecular sinks and clustering. Changing the CSD span can change sink widths and event retention even with identical peak times. The detection contact selects the shank. Verify the coordinate orientation and anatomy first. Larger y is assumed shallower.

| csd_layout | Included eligible ROI contacts |
| --- | --- |
| legacy (default) | Existing spacing rule and first four hilar contacts, retaining deeper regions |
| upper | Shallower regions and the first four hilar contacts, omitting the deeper blade |
| above_hilar | All contacts shallower than the anchor |
| through_hilar | Same as above plus the anchor |
| both | Both blades with the specified hilar cap and no legacy spacing filter |

Set `max_hilar_channels=5` for five or `None` for all in legacy, upper or both. The two anchor layouts ignore this cap. Hilar mode uses the detection contact as the anchor. Molecular mode uses `hilar_channel` or the Hil tag where an anchor is needed.

Use `molecular_channels` to specify mapped contacts for sink measurement independently of the CSD span. For example, provide all mapped molecular contacts on the upper blade to keep the biological region consistent when comparing upper and both. Without an override the detector uses DGmol/molecular regions or the Mol tag. Separate molecular runs are evaluated without filling the intervening hilus. The strongest sink across the selected runs determines the measurement.

Version 0.2 keeps the four-contact default. With folded anatomy the separated sink regions can change results relative to 0.1, even in legacy mode. Old results are not overwritten automatically. Check the channel map and compare retained event identities before interpreting cluster differences.
