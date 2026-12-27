# Motion functions the tracking repairs are checked against

PyMicroglia ships an earlier Motion tracking engine and repairs five of its
functions as it runs (`tracking/repair_composition.py`,
`fragment_observations.py`, `lineage_overlaps.py`, `process_proposals.py` and
`residency_frames.py`). Motion later received the same corrections in its own
code. These files are those corrected functions, copied from the Motion project
on 2026-12-27, so the tests can confirm that each repair still gives Motion's
version without needing the Motion project on the computer.

Only the compared functions are here; the files do not run on their own.
`freeze.py` copies them again from a Motion project folder.
