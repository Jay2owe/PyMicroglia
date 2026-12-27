# From Motion/code/local_lineage_reservations.py
def _trace_events(labels: np.ndarray, lag: np.ndarray, events: list[dict],
                  params: dict
                  ) -> tuple[np.ndarray, pd.DataFrame, pd.DataFrame]:
    domains = np.zeros(labels.shape, np.uint16)
    frame_rows: list[dict] = []
    boundary_rows: list[dict] = []
    maximum_distance = float(
        params["maximum_link_fraction_of_diagonal"]) * float(np.hypot(
            labels.shape[1], labels.shape[2]))
    # Multiple detections can describe the same physical path. Domain
    # numbers retain provenance only; they must never decide cell ownership.
    parents = {int(e["event_number"]): int(e["event_number"]) for e in events}
    owners = {int(e["event_number"]): int(e["owner"]) for e in events}
    event_ids = {int(e["event_number"]): e["event_id"] for e in events}
    overlap_frames = {}
    def find(number):
        while parents[number] != number:
            parents[number] = parents[parents[number]]
            number = parents[number]
        return number
    for event in events:
        number = int(event["event_number"])
        owner = int(event["owner"])
        start = int(event["review_frame"]) - 1
        seed = event["seed"]
        traced: dict[int, tuple[np.ndarray, dict, dict]] = {
            start: (seed, {"status": "seed_duplicate_component"}, {
                "motion_support": np.nan, "supportive_px": 0,
                "distance_px": np.nan})}
        reference = seed
        for frame in range(start - 1, -1, -1):
            body, details = _owner_body(
                labels[frame], owner, reference, maximum_distance, params)
            if body is None:
                boundary_rows.append({
                    "event_id": event["event_id"], "direction": "backward",
                    "boundary_review_frame": frame + 1,
                    "reason": str(details["status"])})
                break
            evidence = motion_support(body, reference, lag[frame])
            if float(evidence["motion_support"]) < float(
                    params["minimum_trace_motion_support"]):
                boundary_rows.append({
                    "event_id": event["event_id"], "direction": "backward",
                    "boundary_review_frame": frame + 1,
                    "reason": "insufficient_motion_support"})
                break
            traced[frame] = (body, details, evidence)
            reference = body
        reference = seed
        for frame in range(start + 1, len(labels)):
            body, details = _owner_body(
                labels[frame], owner, reference, maximum_distance, params)
            if body is None:
                boundary_rows.append({
                    "event_id": event["event_id"], "direction": "forward",
                    "boundary_review_frame": frame + 1,
                    "reason": str(details["status"])})
                break
            evidence = motion_support(reference, body, lag[frame - 1])
            if float(evidence["motion_support"]) < float(
                    params["minimum_trace_motion_support"]):
                boundary_rows.append({
                    "event_id": event["event_id"], "direction": "forward",
                    "boundary_review_frame": frame + 1,
                    "reason": "insufficient_motion_support"})
                break
            traced[frame] = (body, details, evidence)
            reference = body
        for frame, (body, details, evidence) in sorted(traced.items()):
            occupied = domains[frame][body]
            for other in np.unique(occupied):
                other = int(other)
                if not other or other == number:
                    continue
                parents[find(other)] = find(number)
                overlap_frames.setdefault(number, frame + 1)
                overlap_frames.setdefault(other, frame + 1)
            # Record shared support once; all ownership decisions wait until all
            # proposals are traced, so event order cannot choose a winner.
            domains[frame][body & (domains[frame] == 0)] = number
            frame_rows.append({
                "event_id": event["event_id"], "event_number": number,
                "owner": owner, "review_frame": frame + 1,
                "source_frame": frame + 1 + int(params["source_frame_offset"]),
                "body_area_px": int(body.sum()),
                "owner_pixels": int(np.count_nonzero(
                    labels[frame][body] == owner)),
                "nonowner_pixels": int(np.count_nonzero(
                    labels[frame][body] != owner)),
                "motion_support": float(evidence["motion_support"]),
                "supportive_px": int(evidence["supportive_px"]),
                "body_details": json.dumps(details, sort_keys=True),
            })
    group_owners = {}
    for number, owner in owners.items():
        group_owners.setdefault(find(number), set()).add(owner)
    rejected = {number for number in owners if len(group_owners[find(number)]) > 1}
    for number, frame in overlap_frames.items():
        boundary_rows.append({
            "event_id": event_ids[number], "direction": "composition",
            "boundary_review_frame": frame,
            "reason": ("overlap_different_owners_parent_retained" if number in rejected
                       else "overlap_same_owner_shared_path")})
    if rejected:
        for frame in range(len(domains)):
            domains[frame][np.isin(domains[frame], list(rejected))] = 0
    if overlap_frames:
        retained = []
        for row in frame_rows:
            if row["event_number"] in rejected:
                continue
            frame = int(row["review_frame"]) - 1
            mask = domains[frame] == int(row["event_number"])
            if not np.any(mask):
                continue
            row["body_area_px"] = int(mask.sum())
            row["owner_pixels"] = int(np.count_nonzero(labels[frame][mask] == row["owner"]))
            row["nonowner_pixels"] = row["body_area_px"] - row["owner_pixels"]
            retained.append(row)
        frame_rows = retained
    frame_columns = [
        "event_id", "event_number", "owner", "review_frame",
        "source_frame", "body_area_px", "owner_pixels", "nonowner_pixels",
        "motion_support", "supportive_px", "body_details"]
    return (domains, pd.DataFrame(frame_rows, columns=frame_columns),
            pd.DataFrame(boundary_rows, columns=[
                "event_id", "direction", "boundary_review_frame", "reason"]))
