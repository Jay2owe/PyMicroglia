"""Fixed-size intensity footprints translated along supplied cell centroids."""
from __future__ import annotations

from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
from scipy.ndimage import map_coordinates

METHOD_VERSION = '2026-10-06-fixed-centroid-apertures-v1'


def footprint(area_px: float, shape: str, area_fraction: float = 1.) -> np.ndarray:
    """Return fixed sampling offsets; every sample has unit area weight."""
    if not np.isfinite(area_px) or area_px <= 0 or not 0 < area_fraction <= 1:
        raise ValueError('Positive reference area and 0 < area_fraction <= 1 required')
    target = area_px * area_fraction
    if shape == 'circle':
        radius = np.sqrt(target / np.pi)
        axis = np.arange(-int(np.ceil(radius)), int(np.ceil(radius)) + 1)
        y, x = np.meshgrid(axis, axis, indexing='ij')
        keep = y*y + x*x <= radius*radius
        return np.column_stack([y[keep], x[keep]]).astype(float)
    if shape == 'square':
        side = max(1, int(np.floor(np.sqrt(target) + .5)))
        axis = np.arange(side, dtype=float) - (side - 1) / 2
        y, x = np.meshgrid(axis, axis, indexing='ij')
        return np.column_stack([y.ravel(), x.ravel()])
    raise ValueError('shape must be circle or square')


def sample(frame: np.ndarray, y: float, x: float, offsets: np.ndarray) -> dict:
    """Bilinear translation preserves total footprint weight at fractional centres.

    No clipping: an aperture extending beyond the field is missing, rather
    than becoming smaller. Pixel interpolation is spatial measurement only.
    """
    coordinates = offsets + [y, x]
    area = len(offsets)
    result = dict(aperture_area_px=area, signal_mean=np.nan,
                  integrated_density=np.nan, status='missing_centroid')
    if not np.isfinite(coordinates).all():
        return result
    height, width = frame.shape
    if ((coordinates < 0).any() or (coordinates[:, 0] > height - 1).any()
            or (coordinates[:, 1] > width - 1).any()):
        result['status'] = 'outside_field'
        return result
    values = map_coordinates(np.asarray(frame, dtype=float), coordinates.T,
                             order=1, mode='constant', cval=np.nan, prefilter=False)
    if not np.isfinite(values).all():
        result['status'] = 'invalid_pixels'
        return result
    result.update(signal_mean=float(values.mean()), integrated_density=float(values.sum()),
                  status='ok')
    return result


def sample_many(frame: np.ndarray, centres: np.ndarray, stencils: list) -> dict:
    """:func:`sample` for many apertures of one frame, as columns, plus where each lies.

    ``points`` holds every aperture's sampling positions in turn, ``ends`` where
    each aperture's positions stop.
    """
    area = np.array([len(stencil) for stencil in stencils], dtype=np.int64)
    ends = np.cumsum(area)
    points = np.concatenate(stencils) + np.repeat(centres, area, axis=0)
    height, width = frame.shape
    first = ends - area
    finite = np.logical_and.reduceat(np.isfinite(points).all(axis=1), first)
    y, x = points[:, 0], points[:, 1]
    with np.errstate(invalid='ignore'):
        inside = np.logical_and.reduceat((y >= 0) & (x >= 0) & (y <= height - 1) & (x <= width - 1), first)
    ok = finite & inside
    status = np.where(~finite, 'missing_centroid', 'outside_field').astype(object)
    mean, total = np.full(len(area), np.nan), np.full(len(area), np.nan)
    if ok.any():
        values = np.full(len(points), np.nan)
        used = np.repeat(ok, area)
        values[used] = map_coordinates(np.asarray(frame, dtype=float), points[used].T,
                                       order=1, mode='constant', cval=np.nan, prefilter=False)
        good = ok & np.logical_and.reduceat(np.isfinite(values), first)
        status[ok], status[good] = 'invalid_pixels', 'ok'
        for index in np.flatnonzero(good).tolist():
            total[index] = values[first[index]:ends[index]].sum()
        mean[good] = total[good] / area[good]
    return dict(aperture_area_px=area, signal_mean=mean, integrated_density=total, status=status,
                points=points, ends=ends)


def mask_shares(labels: np.ndarray, components: np.ndarray, points: np.ndarray, ends: np.ndarray, chosen: np.ndarray):
    """Share of each chosen aperture on its own mask, and on any other cell's.

    The bilinear weights and their order of addition are those of
    ``map_coordinates(..., order=1)`` applied to a zero/one image.
    """
    own_share, other_share = np.full(len(ends), np.nan), np.full(len(ends), np.nan)
    if not len(chosen):
        return own_share, other_share
    first = np.append(0, ends[:-1])
    at = np.concatenate([np.arange(first[k], ends[k]) for k in chosen])
    wanted = np.repeat(components[chosen], ends[chosen] - first[chosen])
    y, x = points[at, 0], points[at, 1]
    row, col = np.floor(y), np.floor(x)
    down, right = y - row, x - col
    row, col = row.astype(np.int64), col.astype(np.int64)
    height, width = labels.shape
    own, other = np.zeros(len(at)), np.zeros(len(at))
    # A position on the last row or column has no weight beyond it.
    for r, wy in ((row, 1. - down), (np.minimum(row + 1, height - 1), down)):
        for c, wx in ((col, 1. - right), (np.minimum(col + 1, width - 1), right)):
            here = labels[r, c]
            weight = wy * wx
            mine = here == wanted
            own += np.where(mine, weight, 0.)
            other += np.where((here > 0) & ~mine, weight, 0.)
    stop = np.cumsum(ends[chosen] - first[chosen]).tolist()
    for k, a, b in zip(chosen.tolist(), [0, *stop[:-1]], stop):
        own_share[k], other_share[k] = own[a:b].mean(), other[a:b].mean()
    return own_share, other_share


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8*1024*1024), b''): h.update(chunk)
    return h.hexdigest()


def measure(movies, *, output_dir, shapes=('circle',), area_fraction=1., raw_scale=1., claim=''):
    """Measure native TIFFs using centroid CSVs keyed by identity and frame.

    Each movie declares stem, raw, centroids, and optional raw_sha256 and
    masks. Centroid CSVs require identity, frame_index, hours, area_px,
    centroid_y_px and centroid_x_px. Optional component identifies that
    cell in the masks for overlap diagnostics. Existing output is refused.
    """
    import tifffile
    from .signal import centered_frame_mean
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
        # One output row per centroid and shape, in frame order.
        order = np.argsort(c.frame_index.to_numpy(), kind='stable')
        order = order[:int(c.frame_index.notna().sum())]
        c = c.iloc[order]
        frames = c.frame_index.to_numpy()
        identities = [int(v) for v in c.identity]
        centres = np.column_stack([c.centroid_y_px.to_numpy(float), c.centroid_x_px.to_numpy(float)])
        component = (c['qc_component'] if 'qc_component' in c else c['component'] if 'component' in c
                     else pd.Series(0, index=c.index)).to_numpy()
        parts = []
        try:
            with tifffile.TiffFile(raw) as tf:
                pages=tf.series[0].pages
                if c.frame_index.min()<0 or c.frame_index.max()>=len(pages):
                    raise ValueError('Centroid frame index outside source')
                cuts = np.flatnonzero(np.diff(frames)) + 1
                for low, high in zip([0, *cuts.tolist()], [*cuts.tolist(), len(frames)]):
                    if low == high: continue
                    frame=int(frames[low])
                    pixels=pages[frame].asarray().astype(np.float32)*raw_scale
                    labels=masks.series[0].pages[frame].asarray() if masks else None
                    if labels is not None and labels.shape!=pixels.shape: raise ValueError('Masks and raw differ in shape')
                    found=sample_many(pixels, np.repeat(centres[low:high], len(shapes), axis=0),
                                      [offsets[identity,shape] for identity in identities[low:high] for shape in shapes])
                    points,ends=found.pop('points'),found.pop('ends')
                    own=other=np.full(len(ends),np.nan)
                    if labels is not None:
                        part=np.repeat(component[low:high],len(shapes))
                        checked=np.flatnonzero((found['status']=='ok')&(part>0))
                        whole=np.zeros(len(part),np.int64);whole[checked]=part[checked].astype(np.int64)
                        own,other=mask_shares(labels,whole,points,ends,checked)
                    parts.append(dict(found,own_mask_fraction=own,other_foreground_fraction=other))
        finally:
            if masks: masks.close()
        each=len(shapes)
        table=pd.DataFrame(dict(
            stem=movie['stem'],identity=np.repeat(np.array(identities,dtype=np.int64),each),
            frame_index=np.repeat(frames.astype(np.int64),each),hours=np.repeat(c.hours.to_numpy(),each),
            shape=np.tile(np.array(shapes,dtype=object),len(c)),
            reference_mask_area_px=np.repeat(reference.reindex(c.identity).to_numpy(float),each),
            area_fraction=area_fraction,centroid_y_px=np.repeat(c.centroid_y_px.to_numpy(),each),
            centroid_x_px=np.repeat(c.centroid_x_px.to_numpy(),each),
            **{name:np.concatenate([part[name] for part in parts]) for name in
               ('aperture_area_px','signal_mean','integrated_density','status','own_mask_fraction','other_foreground_fraction')}))
        table['integrated_density_mean3']=np.nan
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
