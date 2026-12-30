# Intervention response

Declare intervention and comparison windows, controls and independent samples. Keep conditional response models, observation-bounded timing, rhythm evidence and control contrasts separate.

The public action is `intervention_response`; its request declares `pipeline: "intervention-response"`.
Pass a validated request object or JSON path as `pipeline_request`, with the saved
measurement `run` and a human-written `claim`. Multiple recordings require
pooled tables. `only` selects steps with their prerequisites.

Inspect `pymicroglia describe intervention_response` for current arguments. Request fields
are validated by the workflow before execution. Scientific and presentation
settings are separate. Reuse requires matching code and unmodified evidence.

Open the generated `index.html` for linked outcomes, figures, and exclusions.
Changing presentation reads the exact saved results; it does not silently rerun
scientific calculations. Keep the shared ledgers with copied evidence.

Sample tests that shuffle at random use a fixed `seed`, and shuffle samples in the order
of their names. The same data and settings therefore give the same p-value wherever the
data are kept. Renaming samples or changing the seed can still move the p-value slightly;
a larger `resamples` makes that movement smaller.

## Example to inspect

![Intervention response overview with synthetic data](../plots/images/intervention_response_overview.webp){ loading=lazy }

**Intervention response overview.** Compare the baseline with the response after the intervention. Check effects across independent samples. [See the example and settings](../plots/intervention-response-overview.md).
