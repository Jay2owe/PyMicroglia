# From Motion/code/parallel_identity_repairs.py
def compose_identity_repairs(baseline, baseline_unclaimed, alias_labels,
                            alias_unclaimed, continuity_labels, continuity_unclaimed):
    """Return coherent labels, ledger and an audit; temporary arrays are per frame."""
    arrays = (baseline, baseline_unclaimed, alias_labels, alias_unclaimed,
              continuity_labels, continuity_unclaimed)
    if any(a.shape != baseline.shape for a in arrays) or baseline.ndim != 3:
        raise ValueError('Parallel repairs must use the same movie coordinates')
    nodes, parents, details, bad = {}, [], [], set()

    def find(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    def proposals(t, branch, labels, ledger, *, collect):
        changed = (labels[t] != baseline[t]) | (ledger[t] != baseline_unclaimed[t])
        codes = np.full(changed.shape, -1, np.int32)
        if not np.any(changed):
            return codes
        states = np.column_stack((baseline[t][changed], baseline_unclaimed[t][changed],
                                  labels[t][changed], ledger[t][changed]))
        unique, inverse, counts = np.unique(states, axis=0, return_inverse=True, return_counts=True)
        indices = []
        for state, count in zip(unique, counts):
            key = (branch, *map(int, state))
            if key not in nodes:
                if not collect: raise AssertionError('Proposal changed during composition')
                nodes[key] = len(parents)
                parents.append(len(parents))
                details.append(dict(branch=branch, before_identity=key[1], before_unclaimed=key[2],
                    after_identity=key[3], after_unclaimed=key[4], pixels=0,
                    first_frame=t+1, last_frame=t+1))
            i = nodes[key]
            if collect:
                details[i]['pixels'] += int(count)
                details[i]['last_frame'] = t+1
            indices.append(i)
        codes[changed] = np.asarray(indices, dtype=np.int32)[inverse]
        return codes

    for t in range(len(baseline)):
        foreground = (baseline[t] > 0) | (baseline_unclaimed[t] > 0)
        for labels, ledger in ((baseline, baseline_unclaimed), (alias_labels, alias_unclaimed),
                               (continuity_labels, continuity_unclaimed)):
            if np.any((labels[t] > 0) & (ledger[t] > 0)) or not np.array_equal(
                    (labels[t] > 0) | (ledger[t] > 0), foreground):
                raise ValueError('Parallel proposal has incoherent foreground ownership')
        a = proposals(t, 'alias', alias_labels, alias_unclaimed, collect=True)
        b = proposals(t, 'continuity', continuity_labels, continuity_unclaimed, collect=True)
        overlap = (a >= 0) & (b >= 0)
        for left, right in np.unique(np.column_stack((a[overlap], b[overlap])), axis=0):
            left, right = find(int(left)), find(int(right))
            parents[right] = left
        conflict = overlap & ((alias_labels[t] != continuity_labels[t]) |
                              (alias_unclaimed[t] != continuity_unclaimed[t]))
        bad.update(map(int, np.unique(a[conflict])))
    rejected_roots = {find(i) for i in bad}
    accepted = np.asarray([find(i) not in rejected_roots for i in range(len(parents))], dtype=bool)
    labels, unclaimed = baseline.copy(), baseline_unclaimed.copy()
    for t in range(len(baseline)):
        for branch, proposed, ledger in (('alias', alias_labels, alias_unclaimed),
                                        ('continuity', continuity_labels, continuity_unclaimed)):
            codes = proposals(t, branch, proposed, ledger, collect=False)
            changed = codes >= 0
            if not np.any(changed): continue
            keep = np.zeros(changed.shape, dtype=bool)
            keep[changed] = accepted[codes[changed]]
            labels[t][keep], unclaimed[t][keep] = proposed[t][keep], ledger[t][keep]
    for i, row in enumerate(details):
        row['status'] = 'applied' if accepted[i] else 'unresolved_conflicting_proposals_parent_retained'
    columns = ['branch', 'before_identity', 'before_unclaimed', 'after_identity',
               'after_unclaimed', 'pixels', 'first_frame', 'last_frame', 'status']
    return labels, unclaimed, pd.DataFrame(details, columns=columns)
