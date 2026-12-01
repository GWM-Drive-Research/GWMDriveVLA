"""Portable access to the original packed cache and exported per-token tensors."""
from pathlib import Path
import json, os, copy
import numpy as np
import torch

def read_index(path):
    rows = [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]
    index = {r['token']: r for r in rows}
    if not rows or len(rows) != len(index): raise ValueError('Empty or duplicate-token index')
    return index

def read_row(row, width, condition='clean', training=False):
    entry = row.get('conditions', {}).get(condition, row if condition == 'clean' else None)
    if entry is None: raise ValueError(f'Missing {condition} features for {row["token"]}')
    if entry.get('format') == 'matrix_packed_bf16':
        fields = [('last_hidden_state','last.bf16',np.uint16,(int(entry.get('feature_tokens',2800)),width)),
                  ('history_trajectory','history.f32',np.float32,(4,3)),('status_feature','status.f32',np.float32,(8,))]
        if training: fields.append(('trajectory','trajectory.f32',np.float32,(8,3)))
        result = {}
        for key,filename,dtype,shape in fields:
            size=int(np.prod(shape))*np.dtype(dtype).itemsize
            with (Path(entry['packed_dir'])/filename).open('rb') as f:
                f.seek(int(entry['row'])*size); data=f.read(size)
            if len(data)!=size: raise ValueError(f'Incomplete packed row: {entry["packed_dir"]}')
            value=torch.from_numpy(np.frombuffer(data,dtype=dtype).copy().reshape(shape))
            result[key]=value.view(torch.bfloat16) if key=='last_hidden_state' else value
    else:
        result=torch.load(entry['feature_path'],map_location='cpu',weights_only=True)
        if 'token' in result and result['token']!=row['token']: raise ValueError('Feature/token mismatch')
        result={k:v for k,v in result.items() if torch.is_tensor(v)}
        for old,new in [('hidden','last_hidden_state'),('history','history_trajectory'),('status','status_feature')]:
            if old in result: result[new]=result.pop(old)
    if result['last_hidden_state'].ndim!=2 or result['last_hidden_state'].shape[-1]!=width:
        raise ValueError('Feature width does not match the planner')
    if result['history_trajectory'].shape!=(4,3) or result['status_feature'].shape!=(8,):
        raise ValueError('Native ego history/status must be 4x3 and 8; never zero-fill missing inputs')
    if training and result.get('trajectory',torch.empty(0)).shape!=(8,3): raise ValueError('Missing 8x3 planning target')
    if not all(torch.isfinite(v).all() for v in result.values()): raise ValueError('Non-finite input')
    return result

def online_batch(index, ids, conditions, processor, device):
    from PIL import Image
    from gwmdrivevla.datasets.collate import canonical_collate
    from .native.perturbations import perturb
    samples=[]
    for token in ids:
        sample=copy.deepcopy(index[token]['canonical'])
        image_path=sample['sensors']['images']['cam_f0'][-1]
        if conditions[token]!='clean':
            with Image.open(image_path) as f: image=perturb(f.convert('RGB'),conditions[token],token)
            sample['sensors']['images']['cam_f0']=[np.asarray(image)]
        samples.append(sample)
    batch=processor.prepare(canonical_collate(samples),training=True)
    return {k:v.to(device) if torch.is_tensor(v) else v for k,v in batch.items()}

class ContextStore:
    def __init__(self, index, reference, width, device):
        self.index=index;self.reference=reference;self.width=width;self.device=device
    def _context(self, index, ids):
        rows=[read_row(index[t],self.width) for t in ids]
        return tuple(torch.stack([r[k] for r in rows]).float().to(self.device) for k in ('last_hidden_state','history_trajectory','status_feature'))
    def context(self, ids):
        h,hist,status=self._context(self.index,ids);return h,hist.flatten(1),status
    def reference_context(self, ids):
        h,hist,status=self._context(self.reference,ids);return h,hist.flatten(1),status
