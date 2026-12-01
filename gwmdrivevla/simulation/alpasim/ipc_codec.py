"""Length-prefixed, bounded JSON/numeric/image IPC; no pickle or arbitrary paths."""
from __future__ import annotations
import io
import json
import math
import re
import struct
import zipfile
import numpy as np

REQUEST_LIMIT = 64 * 1024 * 1024
RESPONSE_LIMIT = 2 * 1024 * 1024
HEADER_LIMIT = 64 * 1024
KEY = re.compile(r"^[A-Za-z0-9_-]{1,128}$")


def _json_pairs(pairs):
    result={}
    for k,v in pairs:
        if k in result:
            raise ValueError("duplicate JSON key")
        result[k]=v
    return result


def encode_frame(header, arrays, images, limit_bytes):
    metadata=json.dumps(header,allow_nan=False,separators=(",",":")).encode()
    if len(metadata)>HEADER_LIMIT:
        raise ValueError("header limit exceeded")
    total=len(metadata)
    members=[("header.json",metadata)]
    for key,value in arrays.items():
        if not KEY.fullmatch(key):
            raise ValueError("invalid array key")
        a=np.asarray(value)
        if a.dtype.hasobject or a.dtype.kind not in "biuf":
            raise ValueError("object or nonnumeric array")
        if a.nbytes>limit_bytes:
            raise ValueError("array limit exceeded")
        b=io.BytesIO()
        np.save(b,a,allow_pickle=False)
        total+=len(b.getbuffer())
        members.append(("arrays/"+key+".npy",b.getvalue()))
    for key,value in images.items():
        if not KEY.fullmatch(key) or not isinstance(value,bytes):
            raise ValueError("invalid image key or bytes")
        total+=len(value)
        members.append(("images/"+key,value))
    if total>limit_bytes or len(members)>128:
        raise ValueError("payload limit exceeded")
    b=io.BytesIO()
    with zipfile.ZipFile(b,"w",zipfile.ZIP_STORED) as z:
        for name,data in members:
            z.writestr(name,data)
    payload=b.getvalue()
    if len(payload)>limit_bytes:
        raise ValueError("frame limit exceeded")
    return struct.pack(">I",len(payload))+payload


def decode_frame(frame, limit_bytes):
    if len(frame)<4:
        raise ValueError("missing frame length")
    size=struct.unpack(">I",frame[:4])[0]
    if size>limit_bytes:
        raise ValueError("frame limit exceeded")
    if size!=len(frame)-4:
        raise ValueError("frame length differs")
    arrays={};images={};header=None
    try:
        with zipfile.ZipFile(io.BytesIO(frame[4:])) as z:
            entries=z.infolist()
            if len(entries)>128 or len({i.filename for i in entries})!=len(entries):
                raise ValueError("duplicate or excessive members")
            if sum(i.file_size for i in entries)>limit_bytes:
                raise ValueError("uncompressed payload limit exceeded")
            for i in entries:
                if i.compress_type!=zipfile.ZIP_STORED or i.flag_bits&1:
                    raise ValueError("compressed or encrypted member")
                name=i.filename
                if name=="header.json":
                    if i.file_size>HEADER_LIMIT:
                        raise ValueError("header limit exceeded")
                    header=json.loads(z.read(i),object_pairs_hook=_json_pairs,
                                      parse_constant=lambda x: (_ for _ in ()).throw(ValueError("nonfinite JSON")))
                    if not isinstance(header,dict):
                        raise ValueError("header must be object")
                elif name.startswith("arrays/") and name.endswith(".npy") and KEY.fullmatch(name[7:-4]):
                    data=z.read(i)
                    f=io.BytesIO(data)
                    version=np.lib.format.read_magic(f)
                    if version==(1,0):
                        shape,order,dtype=np.lib.format.read_array_header_1_0(f)
                    elif version==(2,0):
                        shape,order,dtype=np.lib.format.read_array_header_2_0(f)
                    else:
                        raise ValueError("unsupported npy version")
                    expected=math.prod(shape)*dtype.itemsize
                    if dtype.hasobject or dtype.kind not in "biuf" or any(s<0 for s in shape) or expected!=len(data)-f.tell() or expected>limit_bytes:
                        raise ValueError("invalid or excessive numeric array")
                    arrays[name[7:-4]]=np.load(io.BytesIO(data),allow_pickle=False)
                elif name.startswith("images/") and KEY.fullmatch(name[7:]):
                    images[name[7:]]=z.read(i)
                else:
                    raise ValueError("invalid member name")
    except (zipfile.BadZipFile, OSError, EOFError) as exc:
        raise ValueError("invalid frame container") from exc
    if header is None:
        raise ValueError("missing header")
    return header,arrays,images
