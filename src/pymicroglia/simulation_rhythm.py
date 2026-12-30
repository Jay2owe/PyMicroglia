"""Optional optical rhythm test for recorded pixels and detected cell outlines.

Single-plane images only. Emission geometry is approximated by the supplied
detected outlines; no hidden anatomical truth or programmed rhythm is accepted.
Measurements are summed light with local background removed, never pixel means.
Numerical fitting lives in Circadian Workbench and is reached through workbench.
"""
from pathlib import Path
from collections.abc import Mapping
import hashlib
import os
import numpy as np
from scipy import ndimage as ndi
from . import workbench
from ._frame_reader import FileStack, open_stack
from .measure.pieces import in_threads

METHOD_VERSION='2026-10-15-shared-recording-optical-rhythm'
PATTERNS=('uniform','boundary','centre','thin')
BLURS=(1.5,2.5,3.5)
TOGETHER=64  # outlines measured on one sheet


def parameter_choices():
    return dict(processing=['none','asls','mean3','asls_mean3'],selection=['pooled_recording','fixed'],pattern=list(PATTERNS))


def _patterns(mask,patterns):
    distance=ndi.distance_transform_edt(np.pad(mask,1))[1:-1,1:-1]
    edge=mask & ~ndi.binary_erosion(mask);fields=[]
    for name in patterns:
        if name=='uniform':field=mask.astype(float)
        elif name=='boundary':field=edge.astype(float)
        elif name=='centre':field=np.where(mask,distance**2,0.)
        elif name=='thin':field=np.divide(mask,distance**2,out=np.zeros(mask.shape),where=distance>0)
        else:raise ValueError('Unknown emission pattern: '+str(name))
        total=field.sum();fields.append(field/total if total else field)
    return np.array(fields)


def _cell_boxes(labels):
    """``{identity: (first pixel, last pixel)}`` over the whole recording, in identity order."""
    def one(frame):
        y,x=np.nonzero(frame);names,which=np.unique(frame[y,x],return_inverse=True)
        low=np.full((len(names),2),np.iinfo(np.int64).max);high=np.full((len(names),2),-1)
        for axis,at in enumerate((y,x)):
            np.minimum.at(low[:,axis],which,at);np.maximum.at(high[:,axis],which,at)
        return names.tolist(),low,high
    boxes={}
    for names,low,high in in_threads(one,labels):
        for name,lo,hi in zip(names,low,high):
            known=boxes.get(int(name))
            boxes[int(name)]=(lo,hi) if known is None else (np.minimum(known[0],lo),np.maximum(known[1],hi))
    return {name:boxes[name] for name in sorted(boxes)}


def _pattern_fields(sheet,shape,at,full,patterns):
    """:func:`_patterns` of many outlines at once, stacked in one tall image.

    Each outline has an empty margin, so distances never reach its neighbour.
    ``full`` is the size of the cell's whole region and ``at`` the outline's
    corner in it: totals are added up in that layout, which fixes their rounding.
    """
    frames,high,wide=shape
    distance=ndi.distance_transform_edt(np.pad(sheet,1))[1:-1,1:-1]
    fields=np.empty((frames,len(patterns),high,wide))
    for number,name in enumerate(patterns):
        if name=='uniform':field=sheet.astype(float)
        elif name=='boundary':field=(sheet & ~ndi.binary_erosion(sheet)).astype(float)
        elif name=='centre':field=np.where(sheet,distance**2,0.)
        else:field=np.divide(sheet,distance**2,out=np.zeros(sheet.shape),where=distance>0)
        field=field.reshape(shape)
        whole=np.zeros((frames,full[0]*full[1]));frame,y,x=np.nonzero(sheet.reshape(shape))
        whole[frame,(y+at[frame,0])*full[1]+x+at[frame,1]]=field[frame,y,x]
        total=whole.sum(1);total[total==0]=1
        fields[:,number]=field/total[:,None,None]
    return fields


def _channels(raw):
    return raw.shape[1] if raw.ndim==4 else 1


def _measure_cell(raw,labels,cell,box,patterns,blurs,order,annulus):
    """Area, optical responses and light of one identity in every frame."""
    lo=np.maximum(0,box[0]-20);hi=np.minimum(labels.shape[1:],box[1]+21);full=hi-lo
    cropped=labels[:,lo[0]:hi[0],lo[1]:hi[1]];mask=cropped==cell;area=mask.sum((1,2)).astype(float)
    response=np.full((len(order),len(raw)),np.nan)
    measured=np.full((_channels(raw),len(raw)),np.nan);summed=np.full_like(measured,np.nan);background=np.full_like(measured,np.nan)
    present=np.flatnonzero(area);rows=mask.any(2)[present];columns=mask.any(1)[present]
    first=np.stack([rows.argmax(1),columns.argmax(1)],1)
    last=np.stack([full[0]-rows[:,::-1].argmax(1),full[1]-columns[:,::-1].argmax(1)],1)
    # Nothing beyond the widest blur or the ring can change a value that is read.
    margin=int(np.ceil(max(annulus[1],max(int(4*sigma+.5) for sigma in blurs))))+1
    reach=int(np.ceil(annulus[1]))
    for some in range(0,len(present),TOGETHER):
        frames=present[some:some+TOGETHER];corner=first[some:some+TOGETHER]-margin
        size=(last-first)[some:some+TOGETHER].max(0)+2*margin;shape=(len(frames),*size)
        read=slice(margin-reach,int(size[0])-margin+reach);lit=slice(margin,int(size[1])-margin)
        at=[corner[:,axis,None]+np.arange(size[axis]) for axis in (0,1)]
        real=((at[0]>=0)&(at[0]<full[0]))[:,:,None]&((at[1]>=0)&(at[1]<full[1]))[:,None,:]
        seen=cropped[frames[:,None,None],at[0].clip(0,full[0]-1)[:,:,None],at[1].clip(0,full[1]-1)[:,None,:]]
        inside=(seen==cell)&real;sheet=inside.reshape(-1,size[1])
        distance=ndi.distance_transform_edt(~sheet).reshape(shape)
        ring=(distance>=annulus[0])&(distance<=annulus[1])&(seen==0)&real
        fields=_pattern_fields(sheet,shape,corner,full,patterns)
        lit_at,near_at=_Listed(inside),_Listed(ring)
        light=np.empty((len(order),len(lit_at.y)));near=np.empty((len(order),len(near_at.y)))
        for b,sigma in enumerate(blurs):
            # The light starts in the outline's own columns and is read in the rows the ring reaches.
            blurred=np.zeros((*fields.shape[:2],read.stop-read.start,size[1]))
            blurred[...,lit]=ndi.gaussian_filter1d(fields[...,lit],sigma,axis=2,mode='constant',truncate=4)[:,:,read]
            blurred=ndi.gaussian_filter1d(blurred,sigma,axis=3,mode='constant',truncate=4)
            for j,(p,which) in enumerate(order):
                if which==b:
                    field=blurred[:,p]
                    light[j]=field[lit_at.image,lit_at.y-read.start,lit_at.x];near[j]=field[near_at.image,near_at.y-read.start,near_at.x]
        around=raw[frames,lo[0]:hi[0],lo[1]:hi[1]] if raw.ndim==3 else None
        def recorded(listed):
            y,x=corner[listed.image].T
            if around is not None:return around[listed.image,listed.y+y,listed.x+x][None]
            return raw[frames[listed.image],:,listed.y+y+lo[0],listed.x+x+lo[1]].T
        some_ring=near_at.counts>0;kept=frames[some_ring];covered=area[kept]
        response[:,kept]=(lit_at.sums(light)-area[frames]*near_at.medians(near))[:,some_ring]
        summed[:,kept]=lit_at.sums(recorded(lit_at).astype(float))[:,some_ring]
        background[:,kept]=near_at.medians(recorded(near_at))[:,some_ring]
        measured[:,kept]=summed[:,kept]-covered*background[:,kept]
    return area,response,measured,summed,background


class _Listed:
    """The chosen pixels of a stack of small images, image by image in reading order."""

    def __init__(self,chosen):
        self.image,self.y,self.x=np.nonzero(chosen)
        self.counts=np.bincount(self.image,minlength=len(chosen));self.starts=np.cumsum(self.counts)-self.counts

    def sums(self,values):
        """``values[:, one image].sum(1)`` for every image; each needs a pixel."""
        # A leading zero makes reduceat add the pixels in the groups that sum() uses.
        spaced=np.zeros((len(values),values.shape[1]+len(self.counts)))
        spaced[:,np.arange(values.shape[1])+self.image+1]=values
        return np.add.reduceat(spaced,self.starts+np.arange(len(self.counts)),axis=1)

    def medians(self,values):
        """``np.median(values[:, one image], axis=1)`` for every image, NaN where it is empty."""
        out=np.full((len(values),len(self.counts)),np.nan);some=np.flatnonzero(self.counts)
        if values.dtype.kind=='b' or values.dtype==np.float16:
            for k in some:out[:,k]=np.median(values[:,self.starts[k]:self.starts[k]+self.counts[k]],axis=1)
            return out
        if not len(some):return out
        last=np.inf if values.dtype.kind=='f' else np.iinfo(values.dtype).max
        ranked=np.full((len(values),len(self.counts),self.counts.max()),last,values.dtype)
        ranked[:,self.image,np.arange(values.shape[1])-self.starts[self.image]]=values
        missing=np.isnan(ranked).any(2) if values.dtype.kind=='f' else False
        ranked.sort(axis=2);half=self.counts[some]//2;below=half-(self.counts[some]%2==0)
        upper,lower=ranked[:,some,half],ranked[:,some,below]
        if values.dtype.kind!='f':upper,lower=upper.astype(float),lower.astype(float)
        out[:,some]=np.where(half==below,upper,(lower+upper)/2)
        if values.dtype.kind=='f':out[missing]=np.nan
        return out


def prepare_recording(raw,detected_outlines,*,patterns=PATTERNS,blur_grid_pixels=BLURS,annulus_pixels=(5,10)):
    """Prepare every detected identity and channel before shared optical selection.

    Returns numeric responses and measurements only, not a new tracked movie.
    Candidate order matches the accepted prototype (uniform, 2.5 px first).
    """
    raw,labels=(one if isinstance(one,FileStack) else np.asarray(one) for one in (raw,detected_outlines))
    if raw.ndim not in (3,4) or labels.shape!=(raw.shape[0],*raw.shape[-2:]):raise ValueError('Expected single-plane TCYX pixels and matched TYX detected outlines')
    if labels.dtype.kind not in 'biu' or any(np.any(frame<0) for frame in labels):raise ValueError('Detected outlines must contain nonnegative integer cell identities')
    if raw.dtype.kind not in 'biuf' or (raw.dtype.kind=='f' and any(np.isinf(frame).any() for frame in raw)):raise ValueError('Recorded pixels must be real numeric values without infinities')
    patterns=tuple(patterns);blurs=tuple(float(v) for v in blur_grid_pixels)
    if not patterns or len(set(patterns))!=len(patterns) or set(patterns)-set(PATTERNS):raise ValueError('Choose unique supported spatial patterns')
    if not blurs or len(set(blurs))!=len(blurs) or any(not np.isfinite(v) or v<=0 for v in blurs):raise ValueError('Choose unique positive Gaussian blur standard deviations')
    if len(annulus_pixels)!=2 or not np.isfinite(annulus_pixels).all() or not 0<float(annulus_pixels[0])<float(annulus_pixels[1]):raise ValueError('Background annulus radii must be finite, positive and increasing')
    order=[(p,b) for p in range(len(patterns)) for b in range(len(blurs))]
    if 'uniform' in patterns and 2.5 in blurs:
        first=(patterns.index('uniform'),blurs.index(2.5));order.remove(first);order.insert(0,first)
    candidates=[dict(pattern=patterns[p],blur_pixels=blurs[b]) for p,b in order]
    boxes=_cell_boxes(labels)
    if not boxes:raise ValueError('No detected cell identities in outlines')
    def measured_cell(cell):return _measure_cell(raw,labels,cell,boxes[cell],patterns,blurs,order,annulus_pixels)
    entries=[];responses=[];areas=[];values=[];totals=[];backgrounds=[]
    for cell,(area,response,measured,summed,background) in zip(boxes,in_threads(measured_cell,boxes,min(16,os.cpu_count() or 1))):
        for ch in range(_channels(raw)):
            entries.append(dict(cell=cell,channel=ch,label=f'cell{cell}_ch{ch+1}'))
            values.append(measured[ch]);responses.append(response);areas.append(area)
            totals.append(summed[ch]);backgrounds.append(background[ch])
    return dict(entries=entries,values=np.asarray(values),responses=np.asarray(responses),outline_areas=np.asarray(areas),
                raw_totals=np.asarray(totals),background_median=np.asarray(backgrounds),candidates=candidates,
                measurement='Summed recorded light minus outline area times local-annulus median',
                annulus_pixels=list(annulus_pixels))


def _on_disk(path):
    """The stack left on disk, or loaded where its bytes there differ from the array's own."""
    stack=open_stack(path)
    if isinstance(stack,FileStack) and stack.dtype!=stack._stored:
        import tifffile
        return tifffile.imread(path)
    return stack


def _read_pixels(source):
    if isinstance(source,(str,Path)):
        import tifffile
        with tifffile.TiffFile(source) as t:
            series=t.series[0];axes=series.axes;shape=series.shape
            if 'Z' in axes and shape[axes.index('Z')]>1:raise ValueError('Simulation rhythm testing requires a single image plane, not a projection')
            if axes in {'TYX','QYX'}:
                left=_on_disk(source)
                if isinstance(left,FileStack):return left
            raw=series.asarray()
            if 'Z' in axes:raw=np.squeeze(raw,axis=axes.index('Z'));axes=axes.replace('Z','')
            if axes=='CYX':raw=raw[None]
            elif axes=='YX':raw=raw[None,None]
            elif axes not in {'TYX','TCYX','QYX','QCYX'}:raise ValueError('TIFF axes must describe a single-plane time sequence')
        return raw
    return np.asarray(source)


def _fingerprint(array):
    parts=array if isinstance(array,FileStack) else (np.ascontiguousarray(array),)
    digest=hashlib.sha256();digest.update(str(np.shape(parts[0]) if parts is not array else array.shape).encode());digest.update(array.dtype.str.encode())
    for part in parts:digest.update(memoryview(part).cast('B'))
    return digest.hexdigest()


def test_simulation_rhythm(source,*,outlines,times_h=None,interval_hours=None,
                           processing='none',selection='pooled_recording',pattern=None,blur_pixels=None,
                           patterns=PATTERNS,blur_grid_pixels=BLURS,annulus_pixels=(5,10),
                           options=None,control=None,output_dir=None,progress=None):
    """Opt-in rhythm test using recorded pixels and saved detected outlines.

    source is a single-plane TIFF or TYX/TCYX array; outlines is a TYX identity
    TIFF or integer array from tracking. Provide times_h or interval_hours when
    the recording has no time metadata. Every cell/channel selects shared optics
    before preprocessing; emission periods remain independent. An instrumental
    control is retained using the same gate as the existing test_rhythm action.
    """
    from . import rhythm
    if control is None and isinstance(source,(str,Path)):control=rhythm._stored_control(source)
    if control is None:raise rhythm.ControlMissing('No instrumental control for simulation-based rhythm testing. Supply the measured control or run the existing recording controls first.')
    if not isinstance(control,Mapping):raise ValueError('control must be a measured instrumental-control mapping')
    raw=_read_pixels(source)
    if isinstance(outlines,(str,Path)):
        labels=_on_disk(outlines)
    else:labels=np.asarray(outlines)
    if times_h is not None and interval_hours is not None:raise ValueError('Provide times_h or interval_hours, not both')
    if times_h is None and interval_hours is None and isinstance(source,(str,Path)):
        from .series import open_series
        with open_series(source) as opened:times_h=opened.meta.times_h
    if times_h is None:
        if interval_hours is None or isinstance(interval_hours,bool) or not np.isfinite(interval_hours) or interval_hours<=0:
            raise ValueError('A real recording clock is required: times_h or a positive interval_hours')
        times_h=np.arange(len(raw))*float(interval_hours)
    prepared=prepare_recording(raw,labels,patterns=patterns,blur_grid_pixels=blur_grid_pixels,annulus_pixels=annulus_pixels)
    names=[v['label'] for v in prepared['entries']]
    seed=(options or {}).get('seed',20261014)
    seeds=[seed+v['cell']*100+v['channel'] for v in prepared['entries']]
    result=workbench.test_simulation_recording(times_h,prepared['values'],prepared['responses'],prepared['outline_areas'],prepared['candidates'],
             labels=names,processing=processing,selection=selection,pattern=pattern,blur_pixels=blur_pixels,options=options,trace_seeds=seeds,progress=progress)
    lookup={v['label']:v for v in prepared['entries']}
    for row in result['rows']:row.update(cell=lookup[row['label']]['cell'],channel=lookup[row['label']]['channel'])
    result.update(instrumental_control=dict(control),measurement=prepared['measurement'],annulus_pixels=prepared['annulus_pixels'],
                  method_version=METHOD_VERSION,source_fingerprints=dict(recorded_pixels=_fingerprint(raw),detected_outlines=_fingerprint(labels),hours=_fingerprint(np.asarray(times_h,float))),
                  measured_values=prepared['values'],outline_areas=prepared['outline_areas'],raw_totals=prepared['raw_totals'],background_median=prepared['background_median'])
    if output_dir is not None:_save_result(result,output_dir)
    return result


def _clean(value):
    if isinstance(value,dict):return {k:_clean(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [_clean(v) for v in value]
    if isinstance(value,np.ndarray):return _clean(value.tolist())
    if isinstance(value,np.generic):return _clean(value.item())
    if isinstance(value,float) and not np.isfinite(value):return None
    return value


def _save_result(result,output_dir):
    import pandas as pd
    from auto_organotypic.io import write_json
    out=Path(output_dir);out.mkdir(parents=True,exist_ok=True)
    summary=[];curves=[]
    indexes={name:i for i,name in enumerate(result['labels'])}
    for row in result['rows']:
        summary.append({k:v for k,v in row.items() if k not in {'significance','prediction','estimated_emission','processed_input'}})
        for f,t in enumerate(result['hours']):
            index=indexes[row['label']]
            curves.append(dict(label=row['label'],cell=row['cell'],channel=row['channel'],processing=row['processing'],hours=t,
                               recorded_total=result['raw_totals'][index,f],background_median=result['background_median'][index,f],
                               outline_area=result['outline_areas'][index,f],background_removed_total=result['measured_values'][index,f],
                               fit_input=row['processed_input'][f],predicted_recorded_light=row['prediction'][f],estimated_emission=row['estimated_emission'][f]))
    pd.DataFrame(summary).to_csv(out/'simulation_rhythm_results.csv',index=False)
    pd.DataFrame(curves).to_csv(out/'simulation_rhythm_traces.csv',index=False)
    # The document lives in the package's existing hidden metadata folder.
    metadata={k:v for k,v in result.items() if k not in {'rows','hours','measured_values','outline_areas','raw_totals','background_median'}}
    metadata['rows']=[{k:v for k,v in row.items() if k not in {'prediction','estimated_emission','processed_input'}} for row in result['rows']]
    metadata['trace_file']='simulation_rhythm_traces.csv';metadata['result_file']='simulation_rhythm_results.csv'
    write_json(out/'simulation_rhythm.json',_clean(metadata))
