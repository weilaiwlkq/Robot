"""Share immutable MoSAT minibatch inputs; avoid unused GPU graph metadata.
CPU sampling, all learned math, masks, order, and validation remain unchanged.
Only active inside BodyGenAgent.update_params for the pinned MoSAT model.
"""
from collections import OrderedDict
import numpy as np
import torch
import optimized_ops as base
from design_opt.agents import genesis_agent
from design_opt.models.bodygen_policy import BodyGenPolicy
from design_opt.models.bodygen_critic import BodyGenValue
ORIGINAL_UPDATE=genesis_agent.BodyGenAgent.update_params
_active=False
_cache=OrderedDict()
_installed=False

def tensorfy(items,device=torch.device('cpu')):
    if not _active or torch.device(device).type!='cuda' or len(items)<2:return base.tensorfy(items,device)
    if not isinstance(items[0],list):return base._pack(items,device)
    result=[list(item) for item in items]
    # Edges, distances, LapPE/depth/height are not consumed by this MoSAT.
    # Keep them in the CPU trajectory, including all original RNG consumption.
    for field in [0,4]:
        packed=base._pack([item[field] for item in items],device)
        for out,value in zip(result,packed):out[field]=value
    return result

def common(items):
    key=tuple(id(item) for item in items)
    if key in _cache:return _cache[key][1]
    lengths,width,mask_cpu,indices_cpu=base._indices([int(item[3].item()) for item in items])
    device=items[0][0].device;batch=len(items)
    indices=torch.from_numpy(indices_cpu).to(device)
    obs=torch.cat([item[0] for item in items])
    padded_obs=obs.new_zeros(batch*width,obs.shape[-1])
    padded_obs.index_copy_(0,indices,obs)
    bodies=torch.cat([item[4] for item in items])
    assert not obs.requires_grad and not bodies.requires_grad
    padded_body=torch.zeros(batch*width,dtype=torch.int64,device=device)
    padded_body.index_copy_(0,indices,bodies.to(torch.int64))
    data=dict(padded_obs=padded_obs.reshape(batch,width,-1),padding_mask=torch.from_numpy(mask_cpu).to(device),padded_body_ind=padded_body.reshape(batch,width),valid_flat_indices=indices,padded_distances=None,padded_lapPE=None)
    value=(obs,None,None,lengths,np.cumsum(lengths),None,None,None,data)
    if len(_cache)>=3:_cache.popitem(last=False)
    _cache[key]=(tuple(items),value) # hold references: no stale id reuse
    return value

def policy_batch(self,items):
    if not _active or items[0][0].device.type!='cuda':return base.policy_batch(self,items)
    value=common(items)
    return (*value[:-1],dict(value[-1])) # policy crops only its own dictionary

def value_batch(self,items):
    if not _active or items[0][0].device.type!='cuda':return base.value_batch(self,items)
    value=common(items)
    return value[0],value[1],value[2],value[3],value[4],dict(value[-1])

def update(self,batch):
    global _active
    assert not _active
    _cache.clear();_active=True
    try:return ORIGINAL_UPDATE(self,batch)
    finally:_cache.clear();_active=False

def install():
    global _installed
    if _installed:return
    base.install()
    genesis_agent.tensorfy=tensorfy
    BodyGenPolicy.batch_data=policy_batch
    BodyGenValue.batch_data=value_batch
    genesis_agent.BodyGenAgent.update_params=update
    _installed=True

def uninstall():
    global _installed,_active
    genesis_agent.tensorfy=base.tensorfy
    BodyGenPolicy.batch_data=base.policy_batch
    BodyGenValue.batch_data=base.value_batch
    genesis_agent.BodyGenAgent.update_params=ORIGINAL_UPDATE
    _cache.clear();_active=False;_installed=False
