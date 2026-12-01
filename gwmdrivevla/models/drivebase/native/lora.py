"""Unmerged rank-16 adaptation used by DriveBase+."""
from pathlib import Path
import copy,math
import torch
from torch import nn
from torch.nn import functional as F

class LoRALinear(nn.Module):
    def __init__(self,base,rank=16,alpha=32):
        super().__init__();assert isinstance(base,nn.Linear) and rank==16
        self.base=base.requires_grad_(False);self.rank=rank;self.alpha=alpha
        self.A=nn.Parameter(torch.empty(rank,base.in_features,device=base.weight.device,dtype=base.weight.dtype))
        self.B=nn.Parameter(torch.zeros(base.out_features,rank,device=base.weight.device,dtype=base.weight.dtype))
        nn.init.kaiming_uniform_(self.A,a=math.sqrt(5))
    def forward(self,x):return self.base(x)+F.linear(F.linear(x,self.A),self.B)*(self.alpha/self.rank)
    def merged(self):
        with torch.no_grad():self.base.weight.copy_((self.base.weight.float()+(self.B.float()@self.A.float())*(self.alpha/self.rank)).to(self.base.weight.dtype))
        return self.base

def install_rank16(backbone):
    """Exact attention projections of both original 8B towers, no LM output head."""
    model=backbone.model;model.requires_grad_(False);bindings=[]
    for name,module in list(model.named_modules()):
        vision=name.startswith('vision_model.') and name.rsplit('.',1)[-1] in ['qkv','proj']
        language=name.startswith('language_model.') and name.rsplit('.',1)[-1] in ['q_proj','k_proj','v_proj','o_proj']
        if isinstance(module,nn.Linear) and (vision or language):
            parent,key=name.rsplit('.',1);model.get_submodule(parent)._modules[key]=LoRALinear(module);bindings.append(dict(name=name,tower='vision' if vision else 'language',in_features=module.in_features,out_features=module.out_features,rank=16,alpha=32,dropout=0.))
    assert sum(x['tower']=='vision' for x in bindings)==48,'Expected24 vision blocks x qkv/proj'
    assert sum(x['tower']=='language' for x in bindings)==112,'Expected28 LM blocks x q/k/v/o'
    expected=sum(16*(x['in_features']+x['out_features']) for x in bindings)
    assert expected==12451840 and sum(p.numel() for p in model.parameters() if p.requires_grad)==expected
    return bindings

class EndToEndDriveBase(nn.Module):
    def __init__(self,backbone,planner):
        super().__init__();self.backbone=backbone;self.planner=planner;self.bindings=install_rank16(backbone);self.backbone.eval()
    def train(self,mode=True):
        super().train(mode);self.backbone.eval();self.planner.train(mode)
        return self
    def encode_unmerged_features(self,batch):
        # Shared training/extraction path; never merge adapters for production.
        return self.backbone(batch['pixel_values'],batch['questions'],batch['num_patches_list']).hidden_states[-1]
    def forward(self,batch):
        from transformers.feature_extraction_utils import BatchFeature
        # No no_grad/inference_mode, detach, or cached feature path here.
        hidden=self.encode_unmerged_features(batch)
        assert hidden.requires_grad and hidden.shape[-1]==3584
        parameter=next(self.planner.parameters());hidden=hidden.to(parameter);history=batch['history_trajectory'].to(parameter).flatten(1);status=batch['status_feature'].to(parameter)
        return self.planner(hidden,BatchFeature(data={'his_traj':history,'status_feature':status,'state':torch.cat([status,history],1),'action':batch['trajectory'].to(parameter)}))
    def gradient_evidence(self):
        result={}
        for tower,prefix in [('vision','backbone.model.vision_model.'),('language','backbone.model.language_model.'),('planner','planner.')]:
            values=[p.grad.detach().float() for n,p in self.named_parameters() if n.startswith(prefix) and p.requires_grad and p.grad is not None]
            assert values and all(torch.isfinite(v).all() for v in values),tower
            norm=sum(float((v*v).sum()) for v in values)**.5;assert norm>0,tower;result[tower]=norm
        return result
    def merge_for_export(self):
        raise RuntimeError('DriveBase+ requires the unmerged training path')
