"""FP64 batch optimization and GAE used by runner.py."""
import ctypes,inspect,textwrap
from pathlib import Path
from collections import OrderedDict
import numpy as np,torch
import optimized_data_v3 as packing
from design_opt.models.bodygen_critic import BodyGenValue
from design_opt.models.bodygen_policy import BodyGenPolicy
from design_opt.agents import genesis_agent
from khrylib.rl.core.distributions import DiagGaussian,Categorical
ORIGINAL_VALUE=BodyGenValue.forward
ORIGINAL_LOGPROB=BodyGenPolicy.get_log_prob
ORIGINAL_COMMON=packing.common
_registry=None
_cache=OrderedDict()
_force_cpu=False
_installed=False

def clear():
    global _registry
    _registry=None;_cache.clear()

def register(states):
    global _registry
    clear()
    lengths=np.asarray([int(s[3].item()) for s in states],dtype=np.int64)
    kinds=np.asarray([int(s[2].item()) for s in states],dtype=np.int64)
    obs=torch.cat([s[0] for s in states]);body=torch.cat([s[4] for s in states]).to(torch.int64)
    assert not obs.requires_grad
    _registry=dict(refs=states,lookup={id(s):i for i,s in enumerate(states)},lengths=lengths,kinds=kinds,offsets=np.concatenate([[0],np.cumsum(lengths)[:-1]]),obs=torch.cat([obs,obs.new_zeros(1,obs.shape[1])]),body=torch.cat([body,body.new_zeros(1)]),zero=obs.shape[0])

def eligible(items):
    return packing._active and (_force_cpu or items[0][0].device.type=='cuda')

def metadata(items):
    if _registry is not None:
        try:
            ids=np.fromiter((_registry['lookup'][id(s)] for s in items),dtype=np.int64,count=len(items))
            return _registry['lengths'][ids],_registry['kinds'][ids],ids
        except KeyError:pass
    return np.asarray([int(s[3].item()) for s in items],dtype=np.int64),np.asarray([int(s[2].item()) for s in items],dtype=np.int64),None

def common(items):
    if not eligible(items):return ORIGINAL_COMMON(items)
    lengths,kinds,ids=metadata(items)
    if ids is None:return ORIGINAL_COMMON(items)
    key=tuple(id(s) for s in items)
    if key in _cache:return _cache[key][1]
    R=_registry;device=items[0][0].device;width=int(lengths.max())
    mask=np.arange(width)[None,:]<lengths[:,None]
    source=np.where(mask,R['offsets'][ids,None]+np.arange(width)[None,:],R['zero']).reshape(-1)
    indices=torch.from_numpy(source).to(device)
    padded_obs=R['obs'].index_select(0,indices).reshape(len(items),width,-1)
    padded_body=R['body'].index_select(0,indices).reshape(len(items),width)
    valid=torch.from_numpy(np.flatnonzero(mask.reshape(-1))).to(device)
    data=dict(padded_obs=padded_obs,padded_body_ind=padded_body,padding_mask=torch.from_numpy(mask).to(device),valid_flat_indices=valid,padded_distances=None,padded_lapPE=None)
    obs=padded_obs.reshape(-1,padded_obs.shape[-1]).index_select(0,valid)
    value=(obs,None,None,lengths,np.cumsum(lengths),None,None,None,data)
    if len(_cache)>=3:_cache.popitem(last=False)
    _cache[key]=(tuple(items),value)
    return value

def root_transformer(tr,data):
    assert tr.pos_emb_type=='index' and tr.norm_type=='pre'
    x=tr.in_fc(data['padded_obs'])+tr.index_embedding(data['padded_body_ind'])
    mask=data['padding_mask'].unsqueeze(1)
    for block in tr.blocks[:-1]:x=block(x,attn_mask=mask)
    block=tr.blocks[-1];z=block.norm1(x);a=block.attn
    q=a.fc_q(z[:,:1]);k=a.fc_k(z);v=a.fc_v(z)
    root=x[:,:1]+a.scaled_dot_product_attention(q,k,v,mask)
    return (root+block.mlp(block.norm2(root)))[:,0]

def value_forward(self,items):
    if not eligible(items):return ORIGINAL_VALUE(self,items)
    assert self.skel_norm is None and self.attr_norm is None and self.control_norm is None
    _,kinds,_=metadata(items);device=items[0][0].device
    result=items[0][0].new_zeros(len(items),1)
    for kind,prefix in enumerate(['skel','attr','control']):
        chosen=np.flatnonzero(kinds==kind)
        if not len(chosen):continue
        subset=[items[i] for i in chosen];data=common(subset)[-1]
        x=root_transformer(getattr(self,prefix+'_transformer'),data)
        mlp=getattr(self,prefix+'_mlp')
        if mlp is not None:x=mlp(x)
        value=getattr(self,prefix+'_value_head')(x)
        result.index_copy_(0,torch.from_numpy(chosen).to(device),value)
    return result

def policy_logprob(self,items,actions):
    if not eligible(items):return ORIGINAL_LOGPROB(self,items,actions)
    assert self.control_norm is None and self.attr_norm is None and self.skel_norm is None
    lengths,kinds,_=metadata(items);device=items[0][0].device
    all_actions=torch.cat(actions);result=all_actions.new_zeros(len(items),1)
    node_kinds=np.repeat(kinds,lengths)
    for kind,prefix in [(2,'control'),(1,'attr'),(0,'skel')]:
        chosen=np.flatnonzero(kinds==kind)
        if not len(chosen):continue
        subset=[items[i] for i in chosen];data=dict(common(subset)[-1])
        if kind!=2:
            obs=data['padded_obs']
            data['padded_obs']=torch.cat([obs[:,:,:self.attr_fixed_dim],obs[:,:,-self.attr_design_dim:]],dim=-1)
        x=getattr(self,prefix+'_transformer')(data)
        mlp=getattr(self,prefix+'_mlp')
        if mlp is not None:x=mlp(x)
        node_idx=torch.from_numpy(np.flatnonzero(node_kinds==kind)).to(device)
        selected=all_actions.index_select(0,node_idx)
        if kind==0:
            distribution=Categorical(logits=self.skel_action_logits(x),uniform_prob=self.skel_uniform_prob)
            node_lp=distribution.log_prob(selected[:,-1])
        else:
            mean=getattr(self,prefix+'_action_mean')(x)
            std=getattr(self,prefix+'_action_log_std').expand_as(mean).exp()
            distribution=DiagGaussian(mean,std)
            action=selected[:,:self.control_action_dim] if kind==2 else selected[:,self.control_action_dim:-1]
            node_lp=distribution.log_prob(action)
        cumulative=torch.cumsum(node_lp,dim=0)
        endpoints=torch.from_numpy(np.cumsum(lengths[chosen])-1).to(device)
        summed=cumulative.index_select(0,endpoints)
        graph_lp=torch.cat([summed[[0]],summed[1:]-summed[:-1]])
        result.index_copy_(0,torch.from_numpy(chosen).to(device),graph_lp)
    return result

_lib=None
def fast_gae(rewards,next_terminations,next_dones,values,next_values,gamma,tau):
    global _lib
    if _lib is None:
        _lib=ctypes.CDLL(str(Path(__file__).with_name('gae_scan.so')))
        _lib.scan.argtypes=[ctypes.c_int64,ctypes.c_double,ctypes.c_double]+[ctypes.POINTER(ctypes.c_double)]*8
        _lib.scan.restype=None
    tensors=[rewards,next_terminations,next_dones,values,next_values]
    assert all(t.device.type=='cpu' and t.dtype==torch.float64 and not t.requires_grad for t in tensors)
    arrays=[np.ascontiguousarray(t.numpy()) for t in tensors]
    out=[np.empty((rewards.shape[0],1),dtype=np.float64) for _ in range(3)]
    pointers=[a.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) for a in arrays+out]
    _lib.scan(rewards.shape[0],gamma,tau,*pointers)
    return tuple(torch.from_numpy(a) for a in out)

def install():
    global _installed
    if _installed:return
    BodyGenValue.forward=value_forward
    BodyGenPolicy.get_log_prob=policy_logprob
    packing.common=common
    source=textwrap.dedent(inspect.getsource(genesis_agent.BodyGenAgent.estimate_advantages))
    start=source.index('    tensor_type = type(rewards)')
    end=source.index('    design_advantages =',start)
    source=source[:start]+'    deltas, advantages, design_returns = fast_gae(rewards,next_terminations,next_dones,values,next_values,self.gamma,self.tau)\n\n'+source[end:]
    namespace=dict(genesis_agent.__dict__,fast_gae=fast_gae)
    exec(compile(source,'isolated_fast_gae','exec'),namespace)
    genesis_agent.BodyGenAgent.estimate_advantages=namespace['estimate_advantages']
    _installed=True
