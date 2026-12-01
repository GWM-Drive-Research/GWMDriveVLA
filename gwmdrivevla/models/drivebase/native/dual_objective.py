"""Native GRPO objective with separate actor and original BC teacher features."""
import torch

def reference_objective(policy,actor_context,rollout,rewards,reference,teacher_context,bc_coeff=.1):
    """Same native surrogate, clipping/grouping/discount; explicit teacher context.

    Caller binds both contexts to the same ordered tokens/history/status. Actor
    context may be adapted features; teacher context uses the original frozen cache.
    No feature-width projection is used to fabricate teacher inputs.
    """
    G=8;B=rewards.numel()//G;r=rewards.view(B,G)
    advantage=((r-r.mean(1,keepdim=True))/(r.std(1,keepdim=True)+1e-8)).reshape(-1).detach()
    advantage=advantage.clamp(torch.quantile(advantage,0.),torch.quantile(advantage,1.))
    K=rollout.state.shape[1]-1;discount=.6**(K-torch.arange(K,device=r.device)-1);weight=(advantage.view(B,G,1)*discount.view(1,1,K)).reshape(-1)
    logp=policy.log_prob(actor_context,rollout);policy_loss=-(logp.clamp(-5,2).mean(dim=[1,2])*weight).mean()
    actor_base=tuple(x[::G] for x in actor_context)
    teacher_base=teacher_context
    assert teacher_base[0].shape[0]==B and teacher_base[0].shape[-1]==actor_base[0].shape[-1]
    assert torch.equal(actor_base[1],teacher_base[1]) and torch.equal(actor_base[2],teacher_base[2]),'Token/history/status binding mismatch'
    teacher=reference.rollout(teacher_base);bc_logp=policy.log_prob(actor_base,teacher).clamp(-5,2);bc_loss=-bc_logp.view(B,K,rollout.state.shape[2],rollout.state.shape[3]).mean()
    return policy_loss+bc_coeff*bc_loss,policy_loss,bc_loss
