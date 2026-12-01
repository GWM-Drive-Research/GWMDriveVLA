"""Portable execution of the registered IL, unmerged adaptation and GRPO recipes.

The mathematical kernels, batches, epoch order and RNG strings are retained from
the accepted experiments. Cluster leases and absolute paths are not required.
"""
from pathlib import Path
import contextlib, copy, hashlib, json, math, os, random, time
import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from .data import read_index,read_row,online_batch,ContextStore
from .drivebase import build_planner,load_planner
from .native.engine import batch_plan,local_step,reduce_gradients,rng_state,restore_rng

def cpu(value):
    if torch.is_tensor(value):return value.detach().cpu().clone()
    if isinstance(value,dict):return {k:cpu(v) for k,v in value.items()}
    if isinstance(value,(tuple,list)):return type(value)(cpu(v) for v in value)
    return value

def save_torch(path,value):
    path=Path(path);tmp=path.with_suffix(path.suffix+'.tmp');torch.save(value,tmp);tmp.replace(path)

def run(config, output_dir, *, resume=None, max_steps=None, epochs=None):
    cfg=copy.deepcopy(config);recipe=cfg['REPRODUCTION'];stage=recipe['STAGE'].lower()
    if stage not in {'il','adapt','grpo'}:raise ValueError('STAGE must be il, adapt or grpo')
    world=int(os.environ.get('WORLD_SIZE',1));rank=int(os.environ.get('RANK',0));local=int(os.environ.get('LOCAL_RANK',0))
    # The registered IL streams and microbatch boundaries use eight ranks.
    if world!=8:raise ValueError('The released exact-reproduction training recipe requires torchrun with 8 ranks')
    torch.cuda.set_device(local);device=torch.device('cuda',local);torch.set_num_threads(2)
    if not dist.is_initialized():dist.init_process_group('nccl')
    seed=int(cfg['RUN']['SEED']);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    output=Path(output_dir);output.mkdir(parents=True,exist_ok=True)
    if not resume and (output/'latest.pt').exists():raise FileExistsError('Use a new output directory or --resume')
    index=read_index(recipe['INDEX']);tokens=list(index)
    if len(tokens)!=int(recipe.get('EXPECTED_TOKENS',92944)):raise ValueError('Training roster size differs from the registered recipe')
    if any(r.get('role')!='train' for r in index.values()):raise ValueError('Training index must explicitly identify every row as train')
    width={'2b':1536,'8b':3584}[cfg['MODEL']['CONFIG']['VLM_SIZE'].lower()]
    total_epochs=int(recipe['EPOCHS'] if epochs is None else epochs)
    if total_epochs!=int(recipe['EPOCHS']):raise ValueError('Use a separately recorded recipe to change epoch budget')
    steps_epoch=math.ceil(len(tokens)/(64 if stage=='grpo' else 128));total=total_epochs*steps_epoch
    if max_steps is not None and max_steps!=total:raise ValueError('The registered run uses the complete update budget')
    cfg['MODEL']['CONFIG']['INFERENCE_STEPS']=5
    if stage=='grpo':
        model=build_planner(width,5).to(device);root=Path(cfg['MODEL'].get('ASSET_ROOT','.'))
        load_planner(model,root/cfg['MODEL']['CHECKPOINT'],trusted=cfg['MODEL'].get('TRUST_CHECKPOINT',False))
        teacher=build_planner(width,5).to(device)
        load_planner(teacher,recipe['REFERENCE_CHECKPOINT'],trusted=cfg['MODEL'].get('TRUST_CHECKPOINT',False))
        teacher.eval().requires_grad_(False)
        reference=read_index(recipe['REFERENCE_INDEX'])
        if set(reference)!=set(index):raise ValueError('BC reference tokens do not match actor tokens')
        store=ContextStore(index,reference,width,device)
        from .native.scoring import OrderedScorer
        scorer=OrderedScorer(recipe['INDEX'],workers=int(recipe.get('SCORE_WORKERS',6)))
        wrapped=model;params=[p for p in model.parameters() if p.requires_grad]
    else:
        from gwmdrivevla.models import build_model
        from .processor import DriveBaseProcessor
        model=build_model(cfg,device=device).to(device).train()
        processor=DriveBaseProcessor(cfg)
        wrapped=DDP(model,device_ids=[local],broadcast_buffers=False)
        params=[p for p in model.parameters() if p.requires_grad]
    optimizer=torch.optim.AdamW(params,lr=1e-4,betas=(.9,.95),weight_decay=1e-4)
    def train_state():
        if stage=='adapt':
            return {'planner':cpu(model.action_head.state_dict()),'LoRA':{n:cpu(p) for n,p in model.named_parameters() if n.startswith('backbone.') and p.requires_grad}}
        return cpu(model.state_dict())
    def restore_model(state):
        if stage=='adapt':
            model.action_head.load_state_dict(state['planner'],strict=True)
            parameters=dict(model.named_parameters())
            expected={n for n,p in parameters.items() if n.startswith('backbone.') and p.requires_grad}
            if set(state['LoRA'])!=expected:raise ValueError('Resume adapter names differ')
            with torch.no_grad():
                for n,v in state['LoRA'].items():parameters[n].copy_(v)
        else:model.load_state_dict(state,strict=True)
    start=0
    if resume:
        state=torch.load(resume,map_location='cpu',weights_only=False)
        if state['config']!=cfg or state['tokens']!=tokens or state['world']!=world:raise ValueError('Resume recipe/roster/world mismatch')
        restore_model(state['model']);optimizer.load_state_dict(state['optimizer']);start=state['step']
        restore_rng(torch.load(output/state['rng_directory']/f'rng_rank{rank:02d}.pt',weights_only=False))
    if rank==0:(output/'run_manifest.json').write_text(json.dumps({'config':cfg,'world':world,'planned_updates':total,'resume_step':start},indent=2)+'\n')
    def checkpoint(step, final=False):
        cp=output/f'checkpoint_step{step:06d}';cp.mkdir(exist_ok=True)
        save_torch(cp/f'rng_rank{rank:02d}.pt',rng_state());dist.barrier()
        if rank==0:
            state={'model':train_state(),'optimizer':cpu(optimizer.state_dict()),'config':cfg,'tokens':tokens,'world':world,'step':step,'rng_directory':cp.name}
            save_torch(output/'latest.pt',state)
            if final:
                head=model if stage=='grpo' else model.action_head
                save_torch(output/'final.pt',{'model':cpu(head.state_dict()),'completed_epochs':total_epochs,'global_step':step,'config':cfg})
                if stage=='adapt':
                    adapters={n:cpu(p) for n,p in model.named_parameters() if n.startswith('backbone.') and p.requires_grad}
                    save_torch(output/'final_LoRA.pt',{'LoRA':adapters,'config':cfg,'completed_steps':step})
        dist.barrier()
    try:
        current_epoch=None
        for step in range(start,total):
            begin=time.monotonic();epoch,offset=divmod(step,steps_epoch)
            if stage=='grpo':
                lr=1e-4*.5*(1+math.cos(math.pi*epoch/total_epochs))
            else:
                lr=1e-4*(epoch+1)/3 if epoch<3 else 1e-6+.5*(1e-4-1e-6)*(1+math.cos(math.pi*(epoch-3)/(total_epochs-3)))
            for group in optimizer.param_groups:group['lr']=lr
            if stage=='grpo':
                _,ids,blocks=batch_plan(tokens,step,rank,world,seed)
                result=local_step(model,teacher,optimizer,store,scorer,blocks,len(ids),step,'sync',seed=seed,bc_coeff=.1)
                reduce_gradients(model,world);grad=torch.nn.utils.clip_grad_norm_(params,1.)
                if not torch.isfinite(grad):raise FloatingPointError('Non-finite gradient')
                optimizer.step()
                loss=torch.tensor(result['loss'],device=device);dist.all_reduce(loss)
            else:
                if current_epoch!=epoch:
                    order=np.random.default_rng(np.random.SeedSequence([seed,epoch])).permutation(len(tokens));ordered=[tokens[i] for i in order]
                    cperm=np.random.default_rng(np.random.SeedSequence([seed,epoch,505])).permutation(len(tokens))
                    conditions={tokens[j]:['clean','blur4','dim050'][i%3] for i,j in enumerate(cperm)}
                    current_epoch=epoch
                ids=ordered[offset*128:(offset+1)*128]
                if stage=='adapt':
                    micro=int(recipe.get('MICROBATCH',2));local_ids=ids[rank::8];chunks=[local_ids[i:i+micro] for i in range(0,len(local_ids),micro)]
                else:chunks=[list(np.array_split(ids,8)[rank])]
                optimizer.zero_grad(set_to_none=True);loss=torch.zeros((),device=device)
                for mi,chunk in enumerate(chunks):
                    if stage=='adapt':batch=online_batch(index,chunk,conditions,processor,device)
                    else:
                        rows=[read_row(index[t],width,conditions[t],True) for t in chunk]
                        batch={k:torch.stack([row[k] for row in rows]).to(device) for k in rows[0]}
                    micro_id=rank+mi*8
                    v=int.from_bytes(hashlib.sha256(f'train:{seed}:{epoch}:{offset}:{micro_id}'.encode()).digest()[:4],'big')
                    torch.manual_seed(v);torch.cuda.manual_seed_all(v)
                    with wrapped.no_sync() if mi<len(chunks)-1 else contextlib.nullcontext():
                        with torch.autocast('cuda',dtype=torch.bfloat16,enabled=stage=='il' and recipe.get('AMP',False)):
                            value=wrapped(batch)['loss']
                        if not torch.isfinite(value):raise FloatingPointError('Non-finite loss')
                        (value*(len(chunk)*world/len(ids))).backward();loss+=value.detach()*len(chunk)/len(ids)
                grad=torch.nn.utils.clip_grad_norm_(params,1.)
                if not torch.isfinite(grad):raise FloatingPointError('Non-finite gradient')
                optimizer.step();dist.all_reduce(loss)
            if not torch.isfinite(loss) or not torch.isfinite(grad):raise FloatingPointError('Non-finite training loss/gradient')
            if rank==0:
                row={'step':step+1,'total':total,'loss':float(loss),'grad_norm':float(grad),'lr':lr,'seconds':time.monotonic()-begin}
                with (output/'progress.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
                print(json.dumps(row),flush=True)
            if (step+1)%int(recipe.get('SAVE_EVERY',steps_epoch))==0 or step+1==total:checkpoint(step+1,step+1==total)
    finally:
        if stage=='grpo':scorer.close()
        dist.destroy_process_group()
