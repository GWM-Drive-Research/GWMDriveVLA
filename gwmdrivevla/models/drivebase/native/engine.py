"""Frozen microbatch/RNG semantics; overlap only inside one optimizer step."""
import math,random,hashlib,time
from pathlib import Path
import numpy as np
import torch
from .policy import DiffusionPolicy
from .dual_objective import reference_objective
def seed_for(text):return int(hashlib.sha256(text.encode()).hexdigest()[:8],16)%(2**31)
def seed_micro(step,offset,seed=2027):
 v=seed_for(f"train:{seed}:{step}:{offset}")
 torch.manual_seed(v)
 if torch.cuda.is_available():torch.cuda.manual_seed_all(v)
def rng_state():
 return {"python":random.getstate(),"numpy":np.random.get_state(),"torch_cpu":torch.get_rng_state(),"torch_cuda":torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}
def restore_rng(r):
 random.setstate(r["python"]);np.random.set_state(r["numpy"]);torch.set_rng_state(r["torch_cpu"].cpu())
 if r["torch_cuda"]:torch.cuda.set_rng_state_all([v.cpu() for v in r["torch_cuda"]])
def batch_plan(tokens,step,rank=0,world=1,seed=2027):
 nsteps=math.ceil(len(tokens)/64);epoch=step//nsteps
 order=tokens.copy();random.Random(seed_for(f"order:{seed}:{epoch}")).shuffle(order)
 ids=order[(step%nsteps)*64:(step%nsteps+1)*64]
 blocks=[(off,ids[off:off+8]) for off in range(0,len(ids),8)]
 return epoch,ids,[b for i,b in enumerate(blocks) if i%world==rank]
def local_step(actor,teacher,optimizer,store,scorer,blocks,global_n,step,mode,seed=2027,record=False,bc_coeff=.1):
 policy=DiffusionPolicy(actor);reference=DiffusionPolicy(teacher)
 actor.train();optimizer.zero_grad(set_to_none=True)
 result={"loss":0.,"reward_sum":0.,"rollouts":0,"score_wait_seconds":0.,"rollout_seconds":0.,"records":[]}
 def prepare(block):
  off,ids=block;seed_micro(step,off,seed)
  ctx=store.context(ids);teacher_ctx=store.reference_context(ids);rep=tuple(v.repeat_interleave(8,0) for v in ctx)
  ts=time.monotonic();roll=policy.rollout(rep,deterministic=False)
  if roll.actions.is_cuda:torch.cuda.synchronize()
  result["rollout_seconds"]+=time.monotonic()-ts
  assert torch.isfinite(roll.actions).all() and torch.isfinite(roll.log_probs).all()
  after=rng_state();futures=scorer.submit(ids,roll.actions,10.)
  return off,ids,rep,roll,after,futures,teacher_ctx
 def finish(item):
  off,ids,ctx,roll,after,futures,teacher_ctx=item
  ts=time.monotonic();scores=scorer.collect(futures);result["score_wait_seconds"]+=time.monotonic()-ts
  restore_rng(after)
  rv=torch.tensor([v["score"] for group in scores for v in group],device=roll.actions.device,dtype=torch.float32)
  loss,pl,bc=reference_objective(policy,ctx,roll,rv,reference,teacher_ctx,bc_coeff=bc_coeff)
  assert torch.isfinite(loss)
  (loss*(len(ids)/global_n)).backward()
  result["loss"]+=float(loss.detach())*len(ids)/global_n
  result["reward_sum"]+=float(rv.sum());result["rollouts"]+=len(rv)
  if record:result["records"].append({"offset":off,"tokens":ids,"scores":scores,"actions":roll.actions.detach().cpu().tolist()})
 if mode=="sync":
  for b in blocks:finish(prepare(b))
 elif mode=="async":
  pending=prepare(blocks[0]) if blocks else None
  for i in range(len(blocks)):
   future=prepare(blocks[i+1]) if i+1<len(blocks) else None
   finish(pending);pending=future
 else:raise ValueError(mode)
 return result
def reduce_gradients(actor,world):
 if world==1:return
 import torch.distributed as dist
 params=[p for p in actor.parameters() if p.requires_grad]
 # Every local loss is weighted by its share of the GLOBAL batch. SUM, not average.
 flat=torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).reshape(-1) for p in params])
 dist.all_reduce(flat,op=dist.ReduceOp.SUM)
 offset=0
 for p in params:
  n=p.numel();p.grad=flat[offset:offset+n].view_as(p).clone();offset+=n
