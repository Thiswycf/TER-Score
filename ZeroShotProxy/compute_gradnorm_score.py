'''
Copyright (C) 2010-2021 Alibaba Group Holding Limited.
'''


import os, sys, time
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from torch import nn
from utils_func import network_weight_gaussian_init

import torch.nn.functional as F

def compute_nas_score(model, inputs, loss_mode='CE'):
    if isinstance(model, nn.Sequential) and hasattr(model[1], 'is_decoder') and model[1].is_decoder: # for tnb101 encoder+decoder network
        model = model[0]
    model.train()
    model.cuda()
    # model.requires_grad_(True)

    model.zero_grad()

    device = torch.device('cuda:0') if torch.cuda.is_available() else torch.device('cpu')

    network_weight_gaussian_init(model)
        
    inputs = inputs.to(device=device)
    outputs = model(inputs)
    if isinstance(outputs, tuple):
        outputs = outputs[1]

    num_classes = outputs.shape[1]
    y = torch.randint(low=0, high=num_classes, size=[inputs.shape[0]])

    one_hot_y = F.one_hot(y, num_classes).float()
    one_hot_y = one_hot_y.to(device=device)

    if loss_mode == 'CE':
        lossfunc = nn.CrossEntropyLoss().cuda()
    elif loss_mode == 'MSE':
        lossfunc = nn.MSELoss().cuda()
    elif loss_mode == 'L1':
        lossfunc = nn.L1Loss().cuda()

    try:
        loss = lossfunc(outputs, one_hot_y)
    except RuntimeError as e:
        y = torch.rand_like(outputs)
        loss = lossfunc(outputs, y)
    try:
        loss.backward()
    except: # for tnb101 network
        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        if n_params == 0:
            return 0
    norm2_sum = 0
    with torch.no_grad():
        for p in model.parameters():
            if hasattr(p, 'grad') and p.grad is not None:
                norm2_sum += torch.norm(p.grad) ** 2

    grad_norm = float(torch.sqrt(norm2_sum))

    return grad_norm

