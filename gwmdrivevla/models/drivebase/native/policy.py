"""Native diffusion transition-log-probability surrogate and reference policy."""
from abc import ABC, abstractmethod
from dataclasses import dataclass
import torch

@dataclass
class Rollout:
    actions: torch.Tensor
    log_probs: torch.Tensor
    state: object

class Policy(ABC):
    @abstractmethod
    def rollout(self, context, **kwargs): ...
    @abstractmethod
    def log_prob(self, context, rollout): ...

class DiffusionPolicy(Policy):
    def __init__(self, planner):
        self.planner = planner
    def rollout(self, context, **kwargs):
        h,history,status=context
        with torch.no_grad():
            chains,actions=self.planner.sample_chain(h,history,status,**kwargs)
            logp=self.planner.get_logprobs(h,history,status,chains,deterministic=False)
        return Rollout(actions,logp.detach().clone(),chains)
    def log_prob(self, context, rollout):
        h,history,status=context
        return self.planner.get_logprobs(h,history,status,rollout.state,deterministic=False)
    def predict(self,context):
        from transformers.feature_extraction_utils import BatchFeature
        h,history,status=context
        return self.planner.get_action(h,BatchFeature({"his_traj":history,"status_feature":status}))["pred_traj"]

def reference_objective(policy,context,rollout,rewards,reference,bc_coeff=.1):
    """Faithful group-normalized ReCogDrive objective, not PPO-ratio GRPO."""
    G=8
    B=rewards.numel()//G
    r=rewards.view(B,G)
    advantage=((r-r.mean(1,keepdim=True))/(r.std(1,keepdim=True)+1e-8)).reshape(-1).detach()
    advantage=advantage.clamp(torch.quantile(advantage,0.),torch.quantile(advantage,1.))
    K=rollout.state.shape[1]-1
    discount=.6**(K-torch.arange(K,device=r.device)-1)
    weight=(advantage.view(B,G,1)*discount.view(1,1,K)).reshape(-1)
    logp=policy.log_prob(context,rollout)
    policy_loss=-(logp.clamp(-5,2).mean(dim=[1,2])*weight).mean()
    h,hist,status=context
    base=(h[::G],hist[::G],status[::G])
    teacher=reference.rollout(base)
    bc_logp=policy.log_prob(base,teacher).clamp(-5,2)
    bc_loss=-bc_logp.view(B,K,rollout.state.shape[2],rollout.state.shape[3]).mean()
    return policy_loss+bc_coeff*bc_loss,policy_loss,bc_loss
