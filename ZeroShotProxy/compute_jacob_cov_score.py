import os, sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
import numpy as np
from utils_func import *

def get_batch_jacobian(net, x, split_data):
    x.requires_grad_(True)

    N = x.shape[0]
    for sp in range(split_data):
        st=sp*N//split_data
        en=(sp+1)*N//split_data
        y = net(x[st:en])
        if isinstance(y, tuple):
            y = y[1]
        y.backward(torch.ones_like(y))

    if x.grad is None: # for tnb101 network
        return None
    jacob = x.grad.detach()
    x.requires_grad_(False)
    return jacob

def eval_score(jacob):
    corrs = np.corrcoef(jacob)
    v, _  = np.linalg.eig(corrs)
    k = 1e-5
    return -np.sum(np.log(v + k) + 1./(v + k))

def compute_nas_score(model, inputs): # NOTE random_input is IMPORTANT for jacob_cov
    model.zero_grad()
    model.apply(kaiming_normal_fanin_init)
    # network_weight_gaussian_init(model)

    # Compute gradients (but don't apply them)
    jacobs = get_batch_jacobian(model, inputs, split_data=1)
    if jacobs is None: # for tnb101 network
        return np.nan
    jacobs = jacobs.reshape(jacobs.size(0), -1).cpu().numpy()
    # [batch_size, N]

    try:
        jc = eval_score(jacobs)
    except Exception as e:
        # print(e) # Array must not contain infs or NaNs
        jc = np.nan

    return jc