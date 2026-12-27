# From Motion/code/accepted_history.py
def _general_blob_residency(
        labels: np.ndarray, unclaimed: np.ndarray, raw: np.ndarray,
        parent_registry: pd.DataFrame, source_frame_offset: int = 0) -> tuple[
            np.ndarray, np.ndarray, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Discover residency events from first established donor collapse."""
    module = _issue_module(I015, "m5_blob_residency")
    ledger, _, _ = detect_identity_ledger_transfers(labels, raw)
    selected = select_blob_residency_events(ledger)
    settings = _params("issue015", "blob_residency")
    result = labels.copy()
    result_unclaimed = unclaimed.copy()
    ledger_rows: list[dict] = []
    action_rows: list[dict] = []
    manual_rows: list[dict] = []
    foreground = (labels > 0) | (unclaimed > 0)
    for row in selected.itertuples(index=False):
        # Detector frames are one-based within labels, not acquisition frames.
        # The selected event is already the first disappearance; no delay applies.
        source_frame = int(row.imagej_frame) + int(source_frame_offset)
        event = {
            "case_id": str(row.event_id),
            "donor_identity": int(row.donor_identity),
            "host_identity": int(row.host_identity),
            "source_frame": source_frame,
            "residency_activation_source_frame": source_frame,
        }
        eligible, reason = blob_residency_precondition(
            labels, foreground, int(row.donor_identity),
            source_frame, source_frame_offset)
        if not eligible:
            manual_rows.append({
                "event_id": str(row.event_id),
                "donor_identity": int(row.donor_identity),
                "host_identity": int(row.host_identity),
                "source_imagej_frame": source_frame,
                "reason": reason,
                "disposition": "manual_review_no_automatic_change",
            })
            continue
        candidate = result.copy()
        candidate_unclaimed = result_unclaimed.copy()
        try:
            rows, actions = module.process_event(
                candidate, candidate_unclaimed, labels, foreground,
                event, source_frame_offset, settings)
        except ValueError as error:
            manual_rows.append({
                "event_id": str(row.event_id),
                "donor_identity": int(row.donor_identity),
                "host_identity": int(row.host_identity),
                "source_imagej_frame": source_frame,
                "reason": str(error),
                "disposition": "manual_review_no_automatic_change",
            })
            continue
        result, result_unclaimed = candidate, candidate_unclaimed
        ledger_rows.extend(rows)
        action_rows.extend(actions)
    ledger_table = pd.DataFrame(ledger_rows)
    registry = module.merge_residency_registry(parent_registry, ledger_table)
    manual_table = pd.DataFrame(manual_rows, columns=[
        "event_id", "donor_identity", "host_identity",
        "source_imagej_frame", "reason", "disposition"])
    return result, result_unclaimed, registry, ledger_table, manual_table
