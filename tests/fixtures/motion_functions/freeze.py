"""Copy the Motion functions the tracking-repair tests compare with.

    python tests/fixtures/motion_functions/freeze.py <Motion project folder>

Each file here holds only the named functions, exactly as Motion has them.
"""
import ast
import sys
from pathlib import Path

RULES = 'issues/ISSUE-009-completed-feedback-rule-optimization/analysis/completed_feedback_tuning/code/'
FUNCTIONS = {
    'code/accepted_history.py': ('_general_blob_residency',),
    'code/local_lineage_reservations.py': ('_trace_events',),
    'code/parallel_identity_repairs.py': ('compose_identity_repairs',),
    RULES + 'reunite_large_process_groups.py': ('correct',),
    RULES + 'reunite_recurrent_weak_branch_paths.py': ('select_paths',),
}


def extract(source, names):
    source = source.replace('\r\n', '\n')
    found = {n.name: ast.get_source_segment(source, n) for n in ast.parse(source).body
             if isinstance(n, ast.FunctionDef)}
    return '\n\n\n'.join(found[name] for name in names) + '\n'


def main(motion):
    here = Path(__file__).parent
    for path, names in FUNCTIONS.items():
        source = Path(motion).resolve() / path
        long = Path('\\\\?\\' + str(source)) if sys.platform == 'win32' else source
        text = f'# From Motion/{path}\n' + extract(long.read_text(encoding='utf-8'), names)
        (here / source.name).write_text(text, encoding='utf-8', newline='\n')


if __name__ == '__main__':
    main(*sys.argv[1:])
