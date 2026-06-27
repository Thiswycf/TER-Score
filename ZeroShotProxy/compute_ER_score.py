import torch
import scipy
import numpy as np
from utils_func import *
from collections import *

def getFeat(model, inputs):
    model.topo_forward(inputs)
    _, _, edges = model.getTopo()

    feats = []
    for _, _, _data in edges:
        dim = _data.dim()
        if dim > 2:
            b,c,h,w = _data.shape
            if h*w > 1024: # Use pooling at large resolutions
                _data = torch.nn.functional.adaptive_avg_pool2d(_data, (32, 32))
                h, w = 32, 32
            _data = _data.permute(0,2,3,1).contiguous().view(b,h*w,c)
        elif dim == 2: # Linear layers are not processed
            continue
        else:
            raise ValueError(f"Invalid dimension: {dim}")
        feats.append(_data)

    return feats

def compute_nas_score(model, inputs):
    if isinstance(model, nn.Sequential) and hasattr(model[1], 'is_decoder') and model[1].is_decoder: # for tnb101 encoder+decoder network
        model = model[0]
    device = torch.device('cuda:0')
    inputs = inputs.to(device)
    inputs = torch.randn_like(inputs)
    
    kaiming_normal_fanin_init(model)
    feats = getFeat(model, inputs)
    
    score = 0.0
    for i, feat in enumerate(feats):
        # print(f'{i}/{len(featsWithImportance)} feat.shape = {feat.shape}')
        if len(feat) == 0:
            continue
        def get_effective_rank(x):
            ############ 1.Covariance matrix ############
            if x.shape[1] < x.shape[2]: # modify
                x = x.transpose(2, 1)
            mean = x.mean(dim=[0,1], keepdim=True)
            std = x.std(dim=[0,1], keepdim=True)
            x = (x - mean) / (std + 1e-8)
            x = torch.bmm(x.transpose(2, 1), x) / (x.shape[1] - 1)
            ############################################

            ############# 2.Effective Rank #############
            try:
                s = torch.linalg.svdvals(x)
            except Exception as e:
                print(f'{i}/{len(feats)} activation.shape = {feat.shape}')
                raise e
            s /= torch.sum(s, dim=1, keepdim=True)
            entropy = scipy.stats.entropy(s.detach().cpu(), axis=1)
            erank = torch.e ** entropy
            erank = np.nan_to_num(erank)
            ############################################

            return erank.mean()
        score += get_effective_rank(feat)

    torch.cuda.empty_cache()
    
    return score