"""One CSV per scientific table; types live in the shared artefact ledger."""
from pathlib import Path
import csv
import hashlib
import io
import json
import numpy as np
import pandas as pd
from auto_organotypic import store

NAN = float('nan')
_BOOLEAN = {'true': True, 'false': False}

# Native spectral diagnostics can exceed csv's small text-field default.
csv.field_size_limit(2**31-1)


def schema(path):
    entry=store.ledger.entry_for(path) or {}
    return entry.get('extra',{}).get('pipeline_table')


def fingerprint(path):
    """Hash table bytes and their type contract, so schema tampering is detected."""
    path=Path(path);data=path.read_bytes();contract=schema(path) if path.suffix=='.csv' else None
    if contract is not None:data+=b'\0'+json.dumps(contract,sort_keys=True,separators=(',',':')).encode('utf-8')
    return hashlib.sha256(data).hexdigest()


_ENCODE = json.JSONEncoder(ensure_ascii=False,allow_nan=False,separators=(',',':'),sort_keys=True).encode


def _object_encoder():
    """One column's cells as JSON text, each distinct short string encoded once."""
    from ._screening import _json_value
    strings = {}

    def encode(value):
        if type(value) is str:
            text = strings.get(value)
            if text is None:
                text = _ENCODE(value)
                if len(strings) < 4096:
                    strings[value] = text
            return text
        if value is None:
            return 'null'
        return _ENCODE(_json_value(value))

    return encode


def _encoded(column):
    """Every cell of one column as the JSON text its row holds."""
    kind = column.dtype
    if kind == 'float64':
        return [float.__repr__(v) if v - v == 0 else 'null' for v in column.tolist()]
    if kind == 'int64':
        return list(map(int.__repr__, column.tolist()))
    if kind == 'bool':
        return ['true' if v else 'false' for v in column.tolist()]
    return list(map(_object_encoder(), column))


def write(path,frame):
    from auto_organotypic.io import replace_with_retry
    from tempfile import NamedTemporaryFile
    target=Path(path).with_suffix('.csv');target.parent.mkdir(parents=True,exist_ok=True)
    contract={'schema_version':2,'columns':list(frame.columns),'dtypes':{c:str(frame[c].dtype) for c in frame},'cell_encoding':'JSON scalar or nested value'}
    # Preserve space for the parent directories on Windows. The temporary
    # file needs a unique name in the destination folder for atomic replacement.
    stream = NamedTemporaryFile(mode='w', encoding='utf-8', newline='',
                                dir=target.parent, prefix='.', suffix='.partial', delete=False)
    temporary = Path(stream.name)
    try:
        with stream:
            writer=csv.writer(stream);writer.writerow(frame.columns)
            if len(frame.columns):writer.writerows(zip(*(_encoded(frame.iloc[:,i]) for i in range(len(frame.columns)))))
            else:writer.writerows([] for _ in range(len(frame)))
        replace_with_retry(temporary,target)
        store.claim('pipeline-table',store.fingerprint(target),contract,path=target,display_only=False,method_version='2',extra={'pipeline_table':contract})
    finally:
        if temporary.exists():temporary.unlink()
    return target


def read(path):
    path=Path(path)
    if path.suffix=='.json':
        # Existing immutable results are read without migrating their bytes.
        from .._results import read_document
        data=read_document(path)
        if data.get('schema_version')!=1:raise ValueError('unsupported pipeline table schema')
        frame=pd.DataFrame.from_records(data['records'],columns=data['columns']);types=data['dtypes']
    else:
        contract=schema(path)
        if contract is None or contract.get('schema_version')!=2:raise ValueError('Missing or unsupported pipeline table type contract')
        with path.open(encoding='utf-8',newline='') as stream:
            rows=csv.reader(stream);header=next(rows)
            if header!=contract['columns']:raise ValueError('Saved pipeline table columns changed')
            cells=list(rows)
        if any(len(row)!=len(header) for row in cells):raise ValueError('Saved pipeline table row width changed')
        return _decoded(cells,header,contract['dtypes'])
    for column,dtype in types.items():frame[column]=frame[column].astype(dtype)
    return frame


def _decoded(cells, header, types):
    """The typed frame behind rows of JSON text, a column at a time."""
    if not cells or len(set(header)) != len(header):
        decode = _cell_decoder()
        frame = pd.DataFrame([[decode(cell) for cell in row] for row in cells], columns=header)
        for column, dtype in types.items():frame[column]=frame[column].astype(dtype)
        return frame
    columns, others = {}, []
    for name, column in zip(header, zip(*cells)):
        kind = types.get(name)
        try:
            if kind == 'float64':
                columns[name] = np.array([NAN if cell == 'null' else float(cell) for cell in column])
                continue
            if kind == 'int64':
                columns[name] = np.array([int(cell) for cell in column], dtype=np.int64)
                continue
            if kind == 'bool':
                columns[name] = np.array([_BOOLEAN[cell] for cell in column])
                continue
        except (KeyError, ValueError, OverflowError):
            pass
        others.append((name, column))
    if others:
        # Together and by row, so pandas infers each column as it always has.
        decoders = [_cell_decoder() for _ in others]
        rest = pd.DataFrame(list(zip(*(map(decode, column) for decode, (_, column) in zip(decoders, others)))),
                            columns=[name for name, _ in others])
        for name, _ in others:
            columns[name] = rest[name].astype(types[name]) if name in types else rest[name]
    return pd.DataFrame({name: columns[name] for name in header})


def _cell_decoder():
    """Reuse repeated scalar cells within one read, with bounded retained memory.

    Nested values always decode independently: callers may mutate those values.
    No decoded data survives the read, so edits to a saved table remain visible.
    """
    scalars = {}
    missing = object()
    loads = json.loads

    def decode(cell):
        if len(cell) > 128:
            return loads(cell)
        value = scalars.get(cell, missing)
        if value is missing:
            value = loads(cell)
            if len(scalars) < 4096 and not isinstance(value, (list, dict)):
                scalars[cell] = value
        return value

    return decode
