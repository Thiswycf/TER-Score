'''
Copyright (C) 2010-2021 Alibaba Group Holding Limited.
'''



import os, sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from torch import nn
import numpy as np
from utils_func import network_weight_gaussian_init

def compute_nas_score(model, inputs):
    if isinstance(model, nn.Sequential) and hasattr(model[1], 'is_decoder') and model[1].is_decoder: # for tnb101 encoder+decoder network
        model = model[0]
    info = {}
    nas_score_list = []
    device = torch.device('cuda:0')

    repeat = 32
    batch_size = inputs.size(0)
    resolution = inputs.size(2)
    mixup_gamma = 1e-2

    with torch.no_grad():
        for _ in range(repeat):
            network_weight_gaussian_init(model)
            _input = torch.randn(size=[batch_size, 3, resolution, resolution], device=device)
            _input2 = torch.randn(size=[batch_size, 3, resolution, resolution], device=device)
            mixup_input = _input + mixup_gamma * _input2
            output = model.forward_pre_GAP(_input)
            mixup_output = model.forward_pre_GAP(mixup_input)

            nas_score = torch.sum(torch.abs(output - mixup_output), dim=[1, 2, 3])
            nas_score = torch.mean(nas_score)

            # compute BN scaling
            log_bn_scaling_factor = 0.0
            for m in model.modules():
                if isinstance(m, nn.BatchNorm2d):
                    bn_scaling_factor = torch.sqrt(torch.mean(m.running_var))
                    log_bn_scaling_factor += torch.log(bn_scaling_factor)
                pass
            pass
            nas_score = torch.log(nas_score) + log_bn_scaling_factor
            nas_score_list.append(float(nas_score))


    std_nas_score = np.std(nas_score_list)
    avg_precision = 1.96 * std_nas_score / np.sqrt(len(nas_score_list))
    avg_nas_score = np.mean(nas_score_list)


    info['avg_nas_score'] = float(avg_nas_score)
    info['std_nas_score'] = float(std_nas_score)
    info['avg_precision'] = float(avg_precision)
    return avg_nas_score

