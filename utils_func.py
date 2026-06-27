import scipy.stats
import types
import torch
import torch.nn as nn
import numpy as np

def count_parameters_in_MB(model):
  return np.sum(np.prod(v.size()) for name, v in model.named_parameters() if "auxiliary" not in name)/1e6

def Xavier_init(m):
    if isinstance(m, nn.Conv2d) or isinstance(m, nn.Linear):
        # Xavier Uniform initialization
        nn.init.xavier_uniform_(m.weight)
        # Bias initialize to zero
        if m.bias is not None:
            nn.init.zeros_(m.bias)

    elif isinstance(m, nn.BatchNorm2d):
        # Standard initialize BatchNorm：weight=1, bias=0
        nn.init.constant_(m.weight, 1)
        nn.init.constant_(m.bias, 0)

def kaiming_normal_fanin_init(m):
    if isinstance(m, nn.Conv2d) or isinstance(m, nn.Linear):
        nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='relu')
        if hasattr(m, 'bias') and m.bias is not None:
            nn.init.zeros_(m.bias)
    elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
        if m.affine:
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)

def network_weight_gaussian_init(net: nn.Module):
    with torch.no_grad():
        for m in net.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight)
                if hasattr(m, 'bias') and m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight)
                if hasattr(m, 'bias') and m.bias is not None:
                    nn.init.zeros_(m.bias)
            else:
                continue

    return net

def disable_bn(model):
    '''delete BatchNorm layers'''
    for layer in model.modules():
        if isinstance(layer,nn.BatchNorm2d) or isinstance(layer,nn.BatchNorm1d) :
            layer.forward = types.MethodType((lambda _, x: x), layer)

def disable_relu(model):
    '''delete ReLU layers'''
    for layer in model.modules():
        if isinstance(layer,nn.ReLU):
            layer.forward = types.MethodType((lambda _, x: x), layer)

def set_bn_beta(model, beta_value=1e-7):
    """set the beta value of BatchNorm layers"""
    for m in model.modules():
        if isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d)):
            if m.bias is not None:
                m.bias.data.fill_(beta_value)

@torch.no_grad()
def linearize(net):
    signs = {}
    for name, param in net.state_dict().items():
        signs[name] = torch.sign(param)
        param.abs_()
    return signs

# convert to orig values
@torch.no_grad()
def nonlinearize(net, signs):
    for name, param in net.state_dict().items():
        if 'weight_mask' not in name:
            param.mul_(signs[name])

def get_effective_rank(matrix):
    s = torch.linalg.svdvals(matrix)
    s /= torch.sum(s)
    erank = torch.e ** scipy.stats.entropy(s.detach().cpu())
    return np.nan_to_num(erank)


