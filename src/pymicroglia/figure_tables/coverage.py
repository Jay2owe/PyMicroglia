"""Prepare cumulative occupancy classes and their exact field fractions."""
import numpy as np
import pandas as pd
from .._frame_reader import open_stack
from .prepared import PreparedViews


def prepare(source,options):
    path=source.input_path('labels')
    if path is None:raise ValueError('negative-space needs the labels input recorded in the run manifest')
    labels=open_stack(path)
    arrays=[labels];names=['named'];labels_for=['Named cell']
    unclaimed=source.input_path('unclaimed')
    if unclaimed is not None:
        arrays.append(open_stack(unclaimed));names.append('unclaimed');labels_for.append('Unclaimed foreground')
    if any(a.shape!=labels.shape for a in arrays):raise ValueError('Occupancy sources must share one frame-by-row-by-column shape')
    # The code of every pixel only ever gains bits, so one running image counts all frames.
    running=np.zeros(labels.shape[1:],dtype=np.uint16);tallies=np.zeros((len(labels),1<<len(names)),dtype=np.int64)
    mode=options['coverage_view']
    if mode not in {'final','stages'}:raise ValueError('coverage_view must be final or stages')
    count=max(2,int(options['stages'])) if mode=='stages' else 1
    frames=np.unique(np.linspace(0,len(labels)-1,count).round().astype(int)) if mode=='stages' else np.array([len(labels)-1])
    shown=[]
    for frame in range(len(labels)):
        for bit,array in enumerate(arrays):running|=(array[frame]>0).astype(np.uint16)<<bit
        tallies[frame]=np.bincount(running.ravel(),minlength=1<<len(names))
        if frame in frames:shown.append(running.copy())
    classes=[]
    for display_code,code in enumerate(np.flatnonzero(tallies.any(axis=0))):
        members=[i for i in range(len(names)) if code & (1<<i)]
        title='Never occupied' if not members else labels_for[members[0]]+' only' if len(members)==1 and len(names)>1 else ' and '.join(labels_for[i] for i in members)
        classes.append(dict(display_code=display_code,source_code=int(code),source_keys='|'.join(names[i] for i in members),occupancy_class=title,colour={0:'raw',1:'teal',2:'orange',3:'circadian_purple'}[int(code)]))
    hours=np.arange(len(labels),dtype=float)*source.interval/60
    rows=[]
    for frame in range(len(labels)):
        occupied=1.0-float(tallies[frame,0]/running.size)
        for klass in classes:
            pixels=int(tallies[frame,klass['source_code']])
            rows.append(dict(view='all_frames',frame_index=frame,hours=float(hours[frame]),**klass,pixels=pixels,share=float(pixels/running.size),total_occupied_share=occupied))
    table=pd.DataFrame(rows)
    backgrounds=None
    if options['overlay']:
        raw_path=source.input_path('raw')
        if raw_path is not None:
            raw=open_stack(raw_path)
            if raw.ndim!=3 or raw.shape[1:]!=labels.shape[1:] or len(raw)<len(labels):raise ValueError('Raw stack and label stack do not match')
            backgrounds=raw[-len(labels):][frames]
    codes=np.stack(shown);display=np.zeros_like(codes)
    for row in classes:display[codes==row['source_code']]=row['display_code']
    order=[r for r in classes if r['source_code']!=0]+[r for r in classes if r['source_code']==0]
    shares=np.array([table.loc[table.source_code.eq(row['source_code']),'share'].to_numpy() for row in order])
    return PreparedViews({'coverage':dict(table=table.loc[table.frame_index.isin(frames)].copy(),frames=frames,images=display,backgrounds=backgrounds,classes=classes,hours=hours[frames]),
        'composition':dict(table=table,hours=hours,shares=shares,classes=order,total=table.drop_duplicates('frame_index').total_occupied_share.to_numpy())},
        wording=dict(subtitle=f'Final field coverage: {np.count_nonzero(running)/running.size:.1%}.',
            footnote='Named cells have assigned identities. Unclaimed foreground has none. A mixed pixel was occupied by both sources at different times.')),None
