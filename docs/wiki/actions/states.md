# Learn and replay cell states

The `states` action learns a shared vocabulary of cell-frame measurements.
Choose features, learning method, candidate state counts, held-out grouping and
seed. `state_options` supplies remaining validated StateOptions fields.

Training and validation remain distinct. Unsupported state structure is an
explicit result. `replay` applies a saved dictionary without refitting.
Occupancy, transitions, bouts and trajectories describe accepted assignments.
Optional state rhythms use separately configured estimators and significance
tests. Holding out cells is not biological-sample validation.

Install the `states` extra for learning dependencies. The `behaviour_states`
workflow adds declared validation, observed profiles, original-time timelines,
sample comparisons and a linked saved report.

## Example to inspect

![Support for a shared state vocabulary with synthetic data](../plots/images/state_support_summary.webp){ loading=lazy }

**Support for a shared state vocabulary.** Check support for the proposed number of states before using state labels. [See the example and settings](../plots/state-support-summary.md).
