'''
Copyright (C) 2010-2021 Alibaba Group Holding Limited.
'''



import os, sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from torch import nn
import numpy as np

def getgrad(model:torch.nn.Module, grad_dict:dict, step_iter=0):
    if step_iter==0:
        for name,mod in model.named_modules():
            if (isinstance(mod, nn.Conv2d) or isinstance(mod, nn.Linear)) and mod.weight.grad is not None:
                grad_dict[name]=[mod.weight.grad.data.cpu().reshape(-1).numpy()]
    else:
        for name,mod in model.named_modules():
            if (isinstance(mod, nn.Conv2d) or isinstance(mod, nn.Linear)) and mod.weight.grad is not None:
                grad_dict[name].append(mod.weight.grad.data.cpu().reshape(-1).numpy())
    return grad_dict

def caculate_zico(grad_dict):
    # allgrad_array=None
    for i, modname in enumerate(grad_dict.keys()):
        grad_dict[modname]= np.array(grad_dict[modname])
    # nsr_mean_sum = 0
    nsr_mean_sum_abs = 0
    # nsr_mean_avg = 0
    # nsr_mean_avg_abs = 0
    for j, modname in enumerate(grad_dict.keys()):
        nsr_std = np.std(grad_dict[modname], axis=0)
        nonzero_idx = np.nonzero(nsr_std)[0]
        nsr_mean_abs = np.mean(np.abs(grad_dict[modname]), axis=0)
        tmpsum = np.sum(nsr_mean_abs[nonzero_idx]/nsr_std[nonzero_idx])
        if tmpsum==0:
            pass
        else:
            nsr_mean_sum_abs += np.log(tmpsum)
            # nsr_mean_avg_abs += np.log(np.mean(nsr_mean_abs[nonzero_idx]/nsr_std[nonzero_idx]))
    return nsr_mean_sum_abs

def compute_nas_score(model, trainloader, loss_mode='CE'):
    # if isinstance(model, nn.Sequential) and hasattr(model[1], 'is_decoder') and model[1].is_decoder: # for tnb101 encoder+decoder network
    #     model = model[0]
    grad_dict= {}
    model.train()

    if loss_mode == 'CE':
        lossfunc = nn.CrossEntropyLoss().cuda()
    elif loss_mode == 'MSE':
        lossfunc = nn.MSELoss().cuda()
    elif loss_mode == 'L1':
        lossfunc = nn.L1Loss().cuda()

    model.cuda()
    for i, batch in enumerate(trainloader):
        model.zero_grad()
        data,label = batch[0],batch[1]
        data,label=data.cuda(),label.cuda()

        logits = model(data)
        if isinstance(logits, tuple):
            logits = logits[1]
        # print('>>> pre', model[0](data).shape, logits.shape, label.shape, ' <<<')
        if logits.shape[1] == 1:
            logits = logits.squeeze(1)
        label = label.float()
        # print('>>> post', logits.shape, label.shape)
        # x = logits[0]
        # y = label[0]
        # print(f'>>> logits max: {x.max().item():.2f}, min: {x.min().item():.2f}')
        # print(f'>>> label max: {y.max().item():.2f}, min: {y.min().item():.2f}')
        try:
            loss = lossfunc(logits, label)
        except:
            loss = lossfunc(logits, logits)
        try:
            loss.backward()
        except:
            for param in model[1].parameters(): # for tnb101
                param.requires_grad = True
            loss.backward()
        grad_dict= getgrad(model, grad_dict, i)
        
    res = caculate_zico(grad_dict)
    return res
