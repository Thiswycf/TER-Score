'''
Copyright (C) 2010-2021 Alibaba Group Holding Limited.

The implementation of NASWOT score is modified from:
____s://github.com/BayesWatch/nas-without-training
'''



import os, sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from torch import nn
import numpy as np
from utils_func import *

def logdet(K):
    s, ld = np.linalg.slogdet(K)
    return ld

def forward(net, x):
    net.zero_grad()
    x.requires_grad_(True)
    y = net(x)
    if isinstance(y, tuple):
        y = y[1]
    y.backward(torch.ones_like(y))

def compute_nas_score(model, inputs):
    if isinstance(model, nn.Sequential) and hasattr(model[1], 'is_decoder') and model[1].is_decoder: # for tnb101 encoder+decoder network
        model = model[0]
    network_weight_gaussian_init(model)
    device = torch.device('cuda:0')
    input = torch.randn_like(inputs).to(device)

    batch_size = input.size(0)
    model.K = np.zeros((batch_size, batch_size))

    def counting_forward_hook(module, inp, out):
        try:
            if not module.visited_backwards:
                return
            if isinstance(inp, tuple):
                inp = inp[0]
            inp = inp.view(inp.size(0), -1)
            x = (inp > 0).float()
            n = x.shape[1]
            K = x @ x.t()
            K2 = (1. - x) @ (1. - x.t())
            model.K = model.K + K.cpu().numpy() + K2.cpu().numpy()
        except Exception as err:
            print('Error on NASWOT method')
            raise err

    def counting_backward_hook(module, inp, out):
        module.visited_backwards = True

    for name, module in model.named_modules():
        if isinstance(module, nn.ReLU):
            module.visited_backwards = True
            module.register_forward_hook(counting_forward_hook)
            module.register_backward_hook(counting_backward_hook)

    x = input
    try:
        forward(model, x)
    except Exception as e: # for tnb101 network without params
        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        if n_params == 0:
            return 0
        else:
            raise e

    score = logdet(model.K)

    for m in model.modules():
        if isinstance(m, nn.ReLU):
            m._forward_hooks.clear()
            m._backward_hooks.clear()

    return float(score)

