"""Fixed apertures sampled a frame at a time equal the one-aperture route."""
from pathlib import Path
import json

import numpy as np
import pandas as pd
import pytest
import tifffile
from scipy.ndimage import map_coordinates

from pymicroglia.measure.fixed_apertures import METHOD_VERSION, digest, footprint, measure, sample


def one_at_a_time(movies, *, output_dir, shapes=('circle',), area_fraction=1., raw_scale=1., claim=''):
    """Measure native TIFFs using centroid CSVs keyed by identity and frame.

    Each movie declares stem, raw, centroids, and optional raw_sha256 and
    masks. Centroid CSVs require identity, frame_index, hours, area_px,
    centroid_y_px and centroid_x_px. Optional component identifies that
    cell in the masks for overlap diagnostics. Existing output is refused.
    """
    import tifffile
    from pymicroglia.measure.signal import centered_frame_mean
    shapes = tuple(shapes)
    if not shapes or len(set(shapes)) != len(shapes) or not set(shapes) <= {'circle','square'}:
        raise ValueError('Select distinct circle and/or square shapes')
    out = Path(output_dir).resolve()
    if out.exists() and any(out.iterdir()): raise FileExistsError(out)
    out.mkdir(parents=True, exist_ok=True)
    outputs = []; inputs = []; tables = []
    for movie in movies:
        raw = Path(movie['raw']).resolve(); centroids = Path(movie['centroids']).resolve()
        raw_hash = digest(raw)
        if movie.get('raw_sha256') and raw_hash != movie['raw_sha256']:
            raise ValueError('Raw source fingerprint mismatch: '+str(raw))
        inputs += [dict(path=str(raw),sha256=raw_hash),dict(path=str(centroids),sha256=digest(centroids))]
        c = pd.read_csv(centroids)
        required = {'identity','frame_index','hours','area_px','centroid_y_px','centroid_x_px'}
        if not required <= set(c): raise ValueError('Centroid table is missing '+str(required-set(c)))
        if c.duplicated(['identity','frame_index']).any(): raise ValueError('Duplicate centroid keys')
        reference = c[c.area_px.gt(0)].groupby('identity').area_px.median()
        if set(c.identity) != set(reference.index): raise ValueError('Cell without a positive reference area')
        offsets = {(int(identity), shape): footprint(area, shape, area_fraction)
                   for identity,area in reference.items() for shape in shapes}
        masks = None
        if movie.get('masks'):
            maskpath = Path(movie['masks']).resolve()
            masks = tifffile.TiffFile(maskpath)
            inputs.append(dict(path=str(maskpath),sha256=digest(maskpath)))
        rows=[]
        try:
            with tifffile.TiffFile(raw) as tf:
                pages=tf.series[0].pages
                if c.frame_index.min()<0 or c.frame_index.max()>=len(pages):
                    raise ValueError('Centroid frame index outside source')
                for frame, group in c.groupby('frame_index',sort=True):
                    pixels=pages[int(frame)].asarray().astype(np.float32)*raw_scale
                    labels=masks.series[0].pages[int(frame)].asarray() if masks else None
                    if labels is not None and labels.shape!=pixels.shape: raise ValueError('Masks and raw differ in shape')
                    for row in group.to_dict('records'):
                        identity=int(row['identity']);y=row['centroid_y_px'];x=row['centroid_x_px']
                        for shape in shapes:
                            stencil=offsets[identity,shape];measured=sample(pixels,y,x,stencil)
                            qc=dict(own_mask_fraction=np.nan,other_foreground_fraction=np.nan)
                            component=row.get('qc_component',row.get('component',0))
                            if labels is not None and measured['status']=='ok' and component>0:
                                coords=(stencil+[y,x]).T;component=int(component)
                                own=map_coordinates((labels==component).astype(float),coords,order=1,prefilter=False)
                                other=map_coordinates(((labels>0)&(labels!=component)).astype(float),coords,order=1,prefilter=False)
                                qc.update(own_mask_fraction=float(own.mean()),other_foreground_fraction=float(other.mean()))
                            rows.append(dict(stem=movie['stem'],identity=identity,frame_index=int(frame),
                                hours=row['hours'],shape=shape,reference_mask_area_px=float(reference.loc[identity]),
                                area_fraction=area_fraction,centroid_y_px=y,centroid_x_px=x,**measured,**qc))
        finally:
            if masks: masks.close()
        table=pd.DataFrame(rows);table['integrated_density_mean3']=np.nan
        for _,indices in table.groupby(['identity','shape']).groups.items():
            ordered=table.loc[indices].sort_values('frame_index')
            table.loc[ordered.index,'integrated_density_mean3']=centered_frame_mean(
                ordered.integrated_density.to_numpy(float),ordered.frame_index.to_numpy(int))
        path=out/(movie['stem']+'_cell_frame.csv');table.to_csv(path,index=False)
        outputs.append(dict(path=str(path),sha256=digest(path)));tables.append(table)
    combined=pd.concat(tables,ignore_index=True)
    combined_path=out/'cell_frame.csv';combined.to_csv(combined_path,index=False)
    outputs.append(dict(path=str(combined_path),sha256=digest(combined_path)))
    manifest=dict(method_version=METHOD_VERSION,claim=claim,shapes=shapes,area_fraction=area_fraction,
        raw_scale=raw_scale,spatial_sampling='bilinear; fixed unit-weight offset stencil',
        missing_policy='no centroid interpolation; no edge clipping; no variable mask exclusions',
        inputs=inputs,outputs=outputs,rows=len(combined),valid_rows=int(combined.status.eq('ok').sum()))
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    from pymicroglia._results import register_outputs
    register_outputs(out, stage='measure_fixed_apertures', inputs=inputs,
                     settings=dict(method_version=METHOD_VERSION,shapes=shapes,
                                   area_fraction=area_fraction,raw_scale=raw_scale))
    return manifest


@pytest.mark.parametrize("seed", range(6))
def test_saved_tables_are_the_same_bytes(tmp_path, seed):
    rng = np.random.default_rng(seed)
    frames, height, width = 6, 60, 75
    raw = rng.gamma(2, 90, (frames, height, width)).astype([np.float32, np.uint16][seed % 2])
    if seed % 2 == 0:
        raw[2, 20:23, 20:50] = np.nan
    labels = np.zeros(raw.shape, np.uint16)
    rows = []
    for frame in range(frames):
        for cell in range(1, 9):
            y, x = rng.uniform(0, height - 1), rng.uniform(0, width - 1)
            if cell == 1:                                 # touching the last row and column
                y, x = height - 4., width - 4.
            if cell == 2:
                y, x = round(y), round(x)
            grid = np.hypot(*(np.indices((height, width)) - np.array([y, x])[:, None, None]))
            labels[frame][grid < 5] = cell
            rows.append(dict(identity=cell, frame_index=frame, hours=frame * .5, area_px=rng.integers(20, 40),
                             centroid_y_px=np.nan if rng.random() < .1 else y, centroid_x_px=x, component=cell % 7))
    table = pd.DataFrame(rows).sample(frac=1, random_state=seed)
    if seed % 3 == 2:
        table["qc_component"] = np.where(rng.random(len(table)) < .2, np.nan, table.component)
    tifffile.imwrite(tmp_path / "raw.tif", raw, photometric="minisblack")
    tifffile.imwrite(tmp_path / "masks.tif", labels, photometric="minisblack")
    table.to_csv(tmp_path / "centroids.csv", index=False)
    movie = dict(stem="a", raw=str(tmp_path / "raw.tif"), centroids=str(tmp_path / "centroids.csv"))
    if seed != 1:
        movie["masks"] = str(tmp_path / "masks.tif")
    options = dict(shapes=[("circle",), ("square", "circle")][seed % 2], area_fraction=[1., .5][seed % 2],
                   raw_scale=[1., .25][seed // 3])
    before = one_at_a_time([movie], output_dir=tmp_path / "before", **options)
    after = measure([movie], output_dir=tmp_path / "after", **options)
    for name in ("a_cell_frame.csv", "cell_frame.csv"):
        assert (tmp_path / "before" / name).read_bytes() == (tmp_path / "after" / name).read_bytes()
    assert before["valid_rows"] == after["valid_rows"] > 0
