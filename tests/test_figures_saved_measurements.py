"""The port retains original numerical values and independently drawable views."""
import hashlib
import importlib
import pandas as pd
import pytest
from pymicroglia.figure_tables.saved import Tables
from pymicroglia.visualisation.figures import load
from tests.test_motion_parity import FROZEN_RUN,expected,workbench_baseline as load_baseline
workbench_baseline=load_baseline()

CASES=[('regime_ribbon','ribbon'),('regime_transitions','matrix'),('contrast_forest','effects'),
       ('cell_lifecycle_summary',None),('phase_compass','profile'),('sholl_kymograph','kymograph'),('regime_programmes','similarity'),('patch_ledger','coverage'),('regime_reporter_bridge','paired'),('breakout_triggered_average','triggered'),('upheaval_events','raster'),('radial_occupancy_rhythms','matrix'),('recurrence_wall','rate'),('pixel_fate_flow','flow'),('identity_trajectories','map'),('cells_on_screen','counts')]

@pytest.mark.parametrize('key,view',CASES)
def test_original_plotted_data(key,view):
    # Motion's settings and reporter, where later package defaults moved.
    if key in workbench_baseline.FIGURES:
        # Every plotted value passes through a Workbench fit, which moved after 0.8.2.
        assert not workbench_baseline.differences(f'figure_{key}.csv',workbench_baseline.figure_table(key))
        return
    spec=load()[key];module,name=spec.prepare.split(':')
    data,_=getattr(importlib.import_module(module),name)(Tables(FROZEN_RUN,'parity_A1'),workbench_baseline.options(key))
    table=data[view]['table'] if view else pd.concat([d['table'].assign(panel=k) for k,d in data.items() if not d['table'].empty],ignore_index=True,sort=False)
    actual=hashlib.sha256(table.to_csv(index=False,lineterminator='\r\n').encode()).hexdigest()
    assert actual==expected()['figures'][spec.slug]['plotted_sha256']['data/der/figure_data.csv']


def test_lifecycle_empty_nonboundary_events_are_drawable(tmp_path):
    # The frozen source failed with NaN axis limits when only censored events
    # were present. Empty evidence now remains an explicitly empty view.
    from pymicroglia.figure_tables.actions import draw
    draw('cell_lifecycle_events',FROZEN_RUN,stem='parity_A1',view='ledger',output_dir=tmp_path)
    assert (tmp_path/'parity_A1_ledger.svg').is_file()


def test_regime_shuffles_validate_before_allocation():
    from pymicroglia.figure_tables.regimes import transitions
    with pytest.raises(ValueError,match='non-negative integer'):
        transitions(Tables(FROZEN_RUN,'parity_A1'),dict(shuffles=-1,normalise='row'))


def test_breath_negative_cell_count_is_rejected():
    from pymicroglia.figure_tables.exchange import breath
    with pytest.raises(ValueError,match='positive'):
        breath(Tables(FROZEN_RUN,'parity_A1'),dict(cells=-2))


@pytest.mark.parametrize('key', ['patch_ledger','regime_reporter_bridge','breakout_triggered_average','upheaval_events','pixel_fate_flow'])
def test_original_supporting_tables(key):
    spec=load()[key];module,name=spec.prepare.split(':')
    data,_=getattr(importlib.import_module(module),name)(Tables(FROZEN_RUN,'parity_A1'),workbench_baseline.options(key))
    hashes=expected()['figures'][spec.slug]['plotted_sha256']
    matched=0
    for name,table in data.auxiliary.items():
        original=hashes.get('data/der/'+name)
        if original:
            matched+=1
            assert hashlib.sha256(table.to_csv(index=False,lineterminator='\r\n').encode()).hexdigest()==original,name
    assert matched


def test_cells_on_screen_marks_a_temporary_gap():
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    import numpy as np
    from pymicroglia.visualisation.panels.presence import persistence
    events=pd.DataFrame({'event_label':['temporary gap','silent ending'],'marker':['o','x'],'hours':[1.,2.],'row_position':[0,0]})
    figure,axis=plt.subplots()
    drawn=persistence(axis,{'table':events,'hours':np.arange(3.),'identities':[1],'matrix':np.array([[1,2,1]]),'events':events})
    assert len(axis.collections)==3 and drawn is not None
    plt.close(figure)


def test_a_long_outline_in_one_table_cell_can_be_saved(tmp_path):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    from pymicroglia.visualisation import panels
    figure,axis=plt.subplots();axis.plot([0,1])
    panels.save(figure,tmp_path/'long.svg',table={'outline':['1.5,'*50_000]})
    assert (tmp_path/'long.svg').is_file()
    plt.close(figure)
