# From Motion/issues/ISSUE-009-completed-feedback-rule-optimization/analysis/completed_feedback_tuning/code/reunite_recurrent_weak_branch_paths.py
def select_paths(inventory: pd.DataFrame, params: Params = Params()
                 ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Select recurring physical paths; return audit and eligible frame rows."""
    if inventory.empty:
        return pd.DataFrame(), pd.DataFrame(columns=(*EVIDENCE_COLUMNS, "cluster"))
    missing = set(EVIDENCE_COLUMNS) - set(inventory)
    if missing:
        raise ValueError(f"missing inventory fields: {sorted(missing)}")
    # Drop any optional mark or recording columns at the rule boundary.
    evidence = inventory.loc[:, EVIDENCE_COLUMNS].copy()
    # Nearby pieces with one parent identity describe one observation,
    # not independent votes or extra fragment area. Keep the least favourable
    # brightness ratio so repeated contacts cannot strengthen weak-signal proof.
    keys = ["frame", "small_component", "large_name"]
    if evidence.duplicated(keys).any():
        grouped = evidence.groupby(keys, sort=True, dropna=False)
        same_fragment = ["small_name", "small_area", "x", "y", "absorption",
                         "strong_count", "protected_pixels"]
        if grouped[same_fragment].nunique(dropna=False).gt(1).any().any():
            raise ValueError("inconsistent repeated fragment observation")
        aggregation = {column: "first" for column in same_fragment}
        # The representative component is audit metadata, never an eligibility
        # decision. Eligibility uses the complete parent identity and evidence.
        aggregation.update(large_component="min", q95_ratio="max")
        evidence = grouped.agg(aggregation).reset_index().loc[:, EVIDENCE_COLUMNS]
    claimant_count = evidence.groupby(
        ["frame", "small_component"]).large_name.transform("nunique")
    evidence["unique_parent"] = claimant_count.eq(1)
    audits: list[dict] = []
    selected: list[pd.DataFrame] = []
    for (large_name, small_name), group in evidence.groupby(
            ["large_name", "small_name"], sort=True):
        if group.frame.nunique() < params.minimum_path_frames:
            continue
        group = group.copy()
        group["cluster"] = _clusters(group, params)
        for cluster, path in group.groupby("cluster", sort=True):
            frames = int(path.frame.nunique())
            pixels = int(path.small_area.sum())
            strong_fraction = float(path.groupby("frame").strong_count.max().gt(0).mean())
            unique_fraction = float(path.unique_parent.mean())
            protected = int(path.protected_pixels.sum())
            eligible = (
                frames >= params.minimum_path_frames
                and pixels >= params.minimum_path_pixels
                and strong_fraction <= params.maximum_strong_soma_fraction
                and float(path.q95_ratio.median()) <= params.maximum_median_raw_q95_ratio
                and float(path.absorption.median()) >= params.minimum_median_absorption
                and unique_fraction >= params.minimum_unique_parent_fraction
                and protected == 0
            )
            audits.append({
                "large_name": int(large_name), "small_name": int(small_name),
                "cluster": int(cluster), "frames": frames, "pixels": pixels,
                "strong_fraction": strong_fraction,
                "unique_parent_fraction": unique_fraction,
                "median_raw_q95_ratio": float(path.q95_ratio.median()),
                "median_absorption": float(path.absorption.median()),
                "protected_pixels": protected,
                "outcome": "eligible" if eligible else "rejected",
            })
            if eligible:
                selected.append(path)
    audit = pd.DataFrame(audits)
    if not selected:
        return audit, pd.DataFrame(columns=(*EVIDENCE_COLUMNS, "cluster"))
    proposed = pd.concat(selected, ignore_index=True)
    # A component can have two plausible large parents even if each path's
    # unique-frame fraction passes. Reject both complete paths on conflict.
    keys = ["frame", "small_component"]
    conflict = proposed.groupby(keys).large_name.transform("nunique").gt(1)
    if conflict.any():
        bad = proposed.loc[conflict, ["large_name", "small_name", "cluster"]].drop_duplicates()
        for row in bad.itertuples(index=False):
            mask = (audit.large_name.eq(row.large_name)
                    & audit.small_name.eq(row.small_name)
                    & audit.cluster.eq(row.cluster))
            audit.loc[mask, "outcome"] = "competing_eligible_parent"
        proposed = proposed.merge(
            bad.assign(rejected=True),
            on=["large_name", "small_name", "cluster"], how="left")
        proposed = proposed[proposed.rejected.isna()].drop(columns="rejected")
    return audit, proposed
