'''
Copyright (C) 2010-2021 Alibaba Group Holding Limited.
This file is modified from
____s://github.com/SamsungLabs/zero-cost-nas
'''


# Copyright 2021 Samsung Electronics Co., Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     ____://___.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# =============================================================================


import os, sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from torch import nn
from utils_func import *

import torch

def get_layer_metric_array(net, metric):
    metric_array = []

    def dfs_register_forward_hook(layer):
        if len(list(layer.children())) == 0:
            if isinstance(layer, nn.Conv2d) or isinstance(layer, nn.Linear):
                metric_array.append(metric(layer))
            return
        for child in layer.children():
            dfs_register_forward_hook(child)

    dfs_register_forward_hook(net)

    return metric_array

def compute_synflow_per_weight(net, inputs):
    device = inputs.device
    # keep signs of all params
    signs = linearize(net)

    # Compute gradients with input of 1s
    net.zero_grad()
    net.double()
    input_dim = list(inputs[0, :].shape)
    inputs = torch.ones([1] + input_dim).to(device)
    output = net.forward(inputs.double())
    if isinstance(output, tuple):
        output = output[1]
        
    torch.sum(output).backward()

    # select the gradients that we want to use for search/prune
    def synflow(layer):
        if layer.weight.grad is not None:
            return torch.abs(layer.weight * layer.weight.grad)
        else:
            return torch.zeros_like(layer.weight)

    grads_abs = get_layer_metric_array(net, synflow)

    # apply signs of all params
    nonlinearize(net, signs)

    return grads_abs

def compute_nas_score(model, inputs):
    if isinstance(model, nn.Sequential) and hasattr(model[1], 'is_decoder') and model[1].is_decoder: # for tnb101 encoder+decoder network
        model = model[0]
    model.train()
    model.zero_grad()
    model.apply(kaiming_normal_fanin_init)
    disable_bn(model)

    input = torch.randn_like(inputs)
    device = torch.device('cuda:0')
    input = input.to(device)

    try:
        grads_abs_list = compute_synflow_per_weight(net=model, inputs=input)
    except Exception as e: # for tnb101 network without params
        return np.nan # error: torch.sum(output).backward() (output does not require grad and does not have a grad_fn)
    
    return sum(torch.mean(grads_abs).item() for grads_abs in grads_abs_list) / len(grads_abs_list)
