"""Copy/index-only speedups; preserve sample order, shapes, FP64 and training math."""
import numpy as np
import torch
from design_opt.agents import genesis_agent
from design_opt.models.bodygen_policy import BodyGenPolicy
from design_opt.models.bodygen_critic import BodyGenValue
from design_opt.models.transformer import TransformerSimple

ORIGINAL_TENSORFY = genesis_agent.tensorfy
ORIGINAL_POLICY_PAD = BodyGenPolicy.get_padded_obs
ORIGINAL_VALUE_PAD = BodyGenValue.get_padded_obs
ORIGINAL_POLICY_BATCH = BodyGenPolicy.batch_data
ORIGINAL_VALUE_BATCH = BodyGenValue.batch_data
ORIGINAL_TRANSFORMER = TransformerSimple.forward
_installed = False

def _pack(arrays, device):
    # numpy.concatenate owns a fresh buffer, matching original torch.tensor copies.
    if not all(isinstance(a, np.ndarray) and a.dtype == arrays[0].dtype for a in arrays):
        return [torch.tensor(a).to(device) for a in arrays]
    shapes = [a.shape for a in arrays]
    sizes = [a.size for a in arrays]
    joined = np.concatenate([a.reshape(-1) for a in arrays])
    packed = torch.from_numpy(joined).to(device)
    return [part.reshape(shape) for part, shape in zip(packed.split(sizes), shapes)]

def tensorfy(items, device=torch.device('cpu')):
    if torch.device(device).type != 'cuda' or len(items) < 2:
        return ORIGINAL_TENSORFY(items, device)
    if not isinstance(items[0], list):
        return _pack(items, device)
    result = [list(item) for item in items]
    for field in range(len(items[0])):
        if field <= 1 or field == 4 or field >= 7:
            packed = _pack([item[field] for item in items], device)
            for out, value in zip(result, packed):
                out[field] = value
    return result

def _indices(lengths):
    lengths = np.asarray(lengths, dtype=np.int64).reshape(-1)
    width = int(lengths.max())
    mask = np.arange(width)[None, :] < lengths[:, None]
    valid = np.flatnonzero(mask.reshape(-1))
    return lengths, width, mask, valid

def padded(self, obs, num_nodes, distances, lapPE, body_ind):
    # Keep the exact original single-state CPU sampling path.
    if obs[0].device.type != 'cuda' or len(obs) < 2:
        original = ORIGINAL_POLICY_PAD if isinstance(self, BodyGenPolicy) else ORIGINAL_VALUE_PAD
        return original(self, obs, num_nodes, distances, lapPE, body_ind)
    lengths, width, mask_cpu, valid_cpu = _indices(num_nodes)
    batch = len(obs);device = obs[0].device
    valid = torch.from_numpy(valid_cpu).to(device)
    padded_obs = obs[0].new_zeros((batch * width, obs[0].shape[-1]))
    padded_obs.index_copy_(0, valid, torch.cat(obs))
    padded_obs = padded_obs.reshape(batch, width, -1)
    mask = torch.from_numpy(mask_cpu).to(device)
    # Preserve even currently unused fields and their original assignment casts.
    distance_mask = mask_cpu[:, :, None] & mask_cpu[:, None, :]
    distance_indices = torch.from_numpy(np.flatnonzero(distance_mask.reshape(-1))).to(device)
    padded_distances = torch.zeros(batch * width * width, device=device)
    padded_distances.index_copy_(0, distance_indices, torch.cat([d.reshape(-1) for d in distances]).to(padded_distances.dtype))
    padded_distances = padded_distances.reshape(batch, width, width)
    k = lapPE[0].shape[1]
    padded_lap = torch.zeros((batch * width, k), device=device)
    padded_lap.index_copy_(0, valid, torch.cat(lapPE).to(padded_lap.dtype))
    padded_lap = padded_lap.reshape(batch, width, k)
    padded_body = torch.zeros(batch * width, dtype=torch.int64, device=device)
    padded_body.index_copy_(0, valid, torch.cat(body_ind).to(torch.int64))
    return padded_obs, mask, padded_distances, padded_lap, padded_body.reshape(batch, width)

def _batch(original, self, items):
    result = original(self, items)
    if items[0][0].device.type == 'cuda' and len(items) > 1:
        _, _, _, indices = _indices([int(item[3].item()) for item in items])
        result[-1]['valid_flat_indices'] = torch.from_numpy(indices).to(items[0][0].device)
    return result

def policy_batch(self, items):
    return _batch(ORIGINAL_POLICY_BATCH, self, items)

def value_batch(self, items):
    return _batch(ORIGINAL_VALUE_BATCH, self, items)

def transformer_forward(self, data):
    if 'valid_flat_indices' not in data:
        return ORIGINAL_TRANSFORMER(self, data)
    x = self.in_fc(data['padded_obs'])
    if self.pos_emb_type == 'index':
        x = x + self.index_embedding(data['padded_body_ind'])
    elif self.pos_emb_type == 'travel':
        positions = torch.arange(x.shape[1], dtype=torch.long, device=x.device).unsqueeze(0)
        x = x + self.travel_embedding(positions)
    mask = data['padding_mask']
    attention_mask = mask.unsqueeze(1) if mask is not None else None
    for block in self.blocks:
        x = block(x, attn_mask=attention_mask)
    return x.reshape(-1, x.shape[-1]).index_select(0, data['valid_flat_indices'])

def install():
    global _installed
    if _installed:return
    genesis_agent.tensorfy = tensorfy
    BodyGenPolicy.get_padded_obs = padded
    BodyGenValue.get_padded_obs = padded
    BodyGenPolicy.batch_data = policy_batch
    BodyGenValue.batch_data = value_batch
    TransformerSimple.forward = transformer_forward
    _installed = True

def uninstall():
    global _installed
    genesis_agent.tensorfy = ORIGINAL_TENSORFY
    BodyGenPolicy.get_padded_obs = ORIGINAL_POLICY_PAD
    BodyGenValue.get_padded_obs = ORIGINAL_VALUE_PAD
    BodyGenPolicy.batch_data = ORIGINAL_POLICY_BATCH
    BodyGenValue.batch_data = ORIGINAL_VALUE_BATCH
    TransformerSimple.forward = ORIGINAL_TRANSFORMER
    _installed = False
