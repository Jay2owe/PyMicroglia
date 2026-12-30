"""Detected-outline measurements and optional package test, without tracking."""
import numpy as np
import pytest
from scipy import ndimage as ndi
from pymicroglia import simulation_rhythm as simulation


def test_total_measurement_neighbour_exclusion_and_missing_outlines():
    labels=np.zeros((3,35,35),np.uint16);labels[:2,14:18,14:18]=1;labels[:2,14:18,23:27]=2
    raw=np.full((3,2,35,35),10,np.uint16);raw[:2,:,14:18,14:18]=30;raw[:2,:,14:18,23:27]=60000
    prepared=simulation.prepare_recording(raw,labels)
    assert np.all(prepared['values'][:2,:2]==320)
    assert np.isnan(prepared['values'][:,2]).all()
    assert prepared['entries'][0]['cell']==1 and prepared['entries'][1]['channel']==1
    assert prepared['candidates'][0]==dict(pattern='uniform',blur_pixels=2.5)


def test_optional_test_is_public_discoverable_and_keeps_control_gate():
    import pymicroglia as pm
    assert pm.test_simulation_rhythm is simulation.test_simulation_rhythm
    from pymicroglia import catalogue,registry,rhythm
    assert catalogue.action('test_simulation_rhythm')['method']=='simulation_rhythm.test_simulation_rhythm'
    assert registry.REGISTRY.resolve('test_simulation_rhythm') is simulation.test_simulation_rhythm
    assert 'test_simulation_rhythm' in registry.NEEDS_A_CLAIM
    with pytest.raises(rhythm.ControlMissing):
        pm.test_simulation_rhythm(np.zeros((30,35,35)),outlines=np.ones((30,35,35),np.uint16),interval_hours=.5)


def test_known_geometry_control_runs_complete_public_test_and_saves_results(tmp_path):
    # Exact-outline synthetic control with extra geometry information, not a
    # practical detector evaluation. Real-recording parity uses detected masks.
    t=np.arange(81)*.5;labels=np.zeros((len(t),50,50),np.uint16)
    raw=np.full((len(t),2,50,50),10.)
    for f in range(len(t)):
        labels[f,20:29,20:29+(f//7)%3]=1
        outline=labels[f]==1
        field=simulation._patterns(outline,['centre'])[0]
        for channel,period in enumerate([12.3,17.2]):
            raw[f,channel]+=ndi.gaussian_filter(field,2.5,mode='constant',truncate=4)*(1000+180*np.cos(2*np.pi*t[f]/period))
    labels[10:13]=0
    result=simulation.test_simulation_rhythm(raw,outlines=labels,times_h=t,control={'findings':['synthetic optical control']},
        selection='fixed',pattern='centre',blur_pixels=2.5,processing=['none','mean3'],options={'surrogates':9},output_dir=tmp_path)
    assert len(result['rows'])==4
    assert result['instrumental_control']['findings']==['synthetic optical control']
    for row in result['rows']:
        assert abs(row['period_hours']-[12.3,17.2][row['channel']])<.15
        assert np.isnan(row['prediction'][10:13]).all()
    assert (tmp_path/'simulation_rhythm_results.csv').exists()
    assert (tmp_path/'simulation_rhythm_traces.csv').exists()
    assert result['conditions']['pattern']=='centre'


def test_volume_and_nonmatching_clock_are_rejected():
    with pytest.raises(ValueError,match='single-plane'):
        simulation.prepare_recording(np.ones((12,2,3,35,35)),np.ones((12,35,35),np.uint16))
    with pytest.raises(ValueError,match='shapes must match'):
        simulation.test_simulation_rhythm(np.ones((12,35,35)),outlines=np.ones((12,35,35),np.uint16),times_h=np.arange(13),
             control={},selection='fixed',pattern='uniform',blur_pixels=2.5,options={'surrogates':9})


def one_outline_at_a_time(raw, labels, order, patterns, blurs, annulus):
    """The direct route: every cell in every frame on its own."""
    out = {}
    for cell in sorted(int(v) for v in np.unique(labels) if v > 0):
        points = np.argwhere(labels == cell); lo = np.maximum(0, points[:, 1:].min(0) - 20)
        hi = np.minimum(labels.shape[1:], points[:, 1:].max(0) + 21)
        cropped = labels[:, lo[0]:hi[0], lo[1]:hi[1]]; mask = cropped == cell
        response = np.full((len(order), len(raw)), np.nan); light = np.full((3, raw.shape[1], len(raw)), np.nan)
        for f, outline in enumerate(mask):
            distance = ndi.distance_transform_edt(~outline)
            ring = (distance >= annulus[0]) & (distance <= annulus[1]) & (cropped[f] == 0)
            if not outline.any() or not ring.any(): continue
            fields = simulation._patterns(outline, patterns)
            blurred = [ndi.gaussian_filter(fields, (0, s, s), mode='constant', truncate=4) for s in blurs]
            for j, chosen in enumerate(order):
                field = blurred[blurs.index(chosen['blur_pixels'])][patterns.index(chosen['pattern'])]
                response[j, f] = field[outline].sum() - outline.sum() * np.median(field[ring])
            for channel in range(raw.shape[1]):
                image = raw[f, channel, lo[0]:hi[0], lo[1]:hi[1]]
                total, middle = image[outline].astype(float).sum(), float(np.median(image[ring]))
                light[:, channel, f] = total, middle, total - float(outline.sum()) * middle
        out[cell] = response, light
    return out


@pytest.mark.parametrize('kind,annulus,blurs', [('uint16', (5, 10), (1.5, 2.5, 3.5)), ('float32', (1, 2.5), (.8, 6.)), ('float64', (2, 30), (2.5,))])
def test_preparation_equals_one_outline_at_a_time(kind, annulus, blurs):
    rng = np.random.default_rng(3); labels = np.zeros((70, 60, 90), np.uint16)
    for cell in range(1, 9):
        y, x = rng.integers(0, 55), rng.integers(0, 85)
        for f in range(70):
            y, x = np.clip([y + rng.integers(-3, 4), x + rng.integers(-3, 4)], 0, [59, 89])
            if rng.random() < .1: continue
            grown = ndi.gaussian_filter(rng.random((60, 90)), 2); yy, xx = np.mgrid[:60, :90]
            labels[f][((yy - y) ** 2 + (xx - x) ** 2 < rng.integers(1, 60)) & (grown > .45)] = cell * 1000
    raw = (rng.random((70, 2, 60, 90)) * 900).astype(kind)
    if kind == 'float64': raw[rng.random(raw.shape) < 1e-4] = np.nan
    patterns = simulation.PATTERNS
    ready = simulation.prepare_recording(raw, labels, patterns=patterns, blur_grid_pixels=blurs, annulus_pixels=annulus)
    direct = one_outline_at_a_time(raw, labels, ready['candidates'], patterns, blurs, annulus)
    assert [e['cell'] for e in ready['entries'][::2]] == list(direct)
    for index, entry in enumerate(ready['entries']):
        response, light = direct[entry['cell']]
        np.testing.assert_array_equal(ready['responses'][index], response)
        for name, wanted in zip(('raw_totals', 'background_median', 'values'), light[:, entry['channel']]):
            np.testing.assert_array_equal(ready[name][index], wanted)
        np.testing.assert_array_equal(ready['outline_areas'][index], (labels == entry['cell']).sum((1, 2)))


@pytest.mark.parametrize('kind', ['uint16', 'float32'])
def test_stacks_left_on_disk_give_the_same_measurements(tmp_path, kind):
    import tifffile
    rng = np.random.default_rng(5); labels = np.zeros((70, 60, 90), np.uint16)
    for f in range(70):
        labels[f, 5 + f % 9:20 + f % 5, 0:12] = 3; labels[f, 40:55, 60 + f % 20:88] = 7
    raw = (rng.random(labels.shape) * 900).astype(kind)
    tifffile.imwrite(tmp_path / 'raw.tif', raw, photometric='minisblack', metadata={'axes': 'TYX'})
    tifffile.imwrite(tmp_path / 'labels.tif', labels, photometric='minisblack')
    on_disk = simulation._read_pixels(tmp_path / 'raw.tif'), simulation._on_disk(tmp_path / 'labels.tif')
    assert all(isinstance(one, simulation.FileStack) for one in on_disk)
    assert [simulation._fingerprint(one) for one in on_disk] == [simulation._fingerprint(one) for one in (raw, labels)]
    found, expected = simulation.prepare_recording(*on_disk), simulation.prepare_recording(raw[:, None], labels)
    assert found['entries'] == expected['entries']
    for name in ('values', 'responses', 'outline_areas', 'raw_totals', 'background_median'):
        np.testing.assert_array_equal(found[name], expected[name])
