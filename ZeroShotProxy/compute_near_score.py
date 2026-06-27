#!/usr/bin/python3

"""
Implementation of Network Expressivity by Activation Rank (NEAR)
"""

import torch
import scipy
import numpy as np
from torch import nn


def __reset_weights(m):
    if hasattr(m, "reset_parameters"):
        m.reset_parameters()

def get_effective_rank(matrix, return_singular_values=False):
    """
    Calculates the effective rank of a matrix.

    Args:
        matrix (torch.Tensor): Input matrix.
        return_singular_values (bool, optional): If True, also returns the singular values. Default is False.

    Returns:
        float or tuple: Effective rank of the matrix. If `return_singular_values` is True, returns a tuple
        containing the effective rank and the singular values.
    """
    s = torch.linalg.svdvals(matrix)  # pylint: disable-msg=not-callable
    if return_singular_values:
        singular_values = s.detach().clone()
    s /= torch.sum(s)
    erank = torch.e ** scipy.stats.entropy(s.detach().cpu())
    if return_singular_values:
        return np.nan_to_num(erank), singular_values
    return np.nan_to_num(erank)

def __get_near_score(model, dataloader, layer_index=None):
    # pylint: disable-msg=too-many-locals
    # pylint: disable-msg=unused-argument
    """
    Calculates the NEAR score of a given neural network.

    Args:
        model (torch.nn.Module): The neural network model.
        dataloader (torch.utils.data.DataLoader): DataLoader for input data.
        layer_index (int, optional): The index of the layer for which to calculate the NEAR score.
                                     If None, calculate the NEAR score for the whole model.

    Returns:
        float: The NEAR score.
    """
    device = torch.device('cuda:0')
    hooks = []
    activations = []
    finished = []
    called = set()

    def get_activation(layer_id):
        def hook(model, input, output):
            # pylint: disable-msg=redefined-builtin
            called.add(layer_id)
            if isinstance(output, tuple):
                output = output[0]
            size = output.shape[-1] # w
            if output.dim() > 2:
                output = torch.transpose(output, 1, 3).flatten(0, 2) # bchw -> bwhc -> b*w*h,c
            activations[layer_id] = torch.cat((activations[layer_id], output), dim=0)
            if activations[layer_id].shape[0] >= activations[layer_id].shape[1]: # for activations: shape[0] == shape[1]
                start = (
                    np.random.randint(0, activations[layer_id].shape[0] // size - 1) * size
                    if activations[layer_id].shape[0] // size - 1 > 0
                    else 0
                )
                end = start + activations[layer_id].shape[1] # c
                activations[layer_id] = activations[layer_id][start:end]
                hooks[layer_id].remove()
                finished.append(layer_id)

        return hook

    activation_functions = tuple(
        getattr(torch.nn, fct) for fct in torch.nn.modules.activation.__all__
    )

    # layer_id = 0
    # def dfs_register_forward_hook(module):
    #     nonlocal layer_id
    #     if not len(list(module.children())):
    #         if hasattr(module, "weight") or isinstance(module, activation_functions):
    #             activations.append(torch.tensor([], device=torch.device('cuda:0')))
    #             hook = module.register_forward_hook(get_activation(layer_id))
    #             layer_id += 1
    #             hooks.append(hook)
    #         return
    #     for child in module.children():
    #         # if not hasattr(module, "is_decoder"):
    #         #     dfs_register_forward_hook(child)
    #         dfs_register_forward_hook(child)

    # dfs_register_forward_hook(model)

    layer_stack = [
        module
        for name, module in model.named_modules()
        if hasattr(module, "weight") or isinstance(module, activation_functions)
    ]
    if layer_index is not None:
        layer_stack = [layer_stack[layer_index]]
    for layer_id, layer in enumerate(layer_stack):
        activations.append(torch.tensor([], device=torch.device('cuda:0')))
        hook = layer.register_forward_hook(get_activation(layer_id))
        hooks.append(hook)

    for X, _ in dataloader:  # pylint: disable=invalid-name
        X.to(device)
        model(X)
        if len(finished) == len(called): # until all activations: shape[0] == shape[1]
            break

    score = 0.0
    for activation in activations:
        if len(activation) == 0:
            continue
        score += get_effective_rank(activation)
    return score

def compute_nas_score(model, dataloader, layer_index=None, repetitions=1):
    """
    Calculates the average NEAR score.

    Args:
        model (torch.nn.Module): The neural network model.
        dataloader (torch.utils.data.DataLoader): DataLoader for input data.
        layer_index (int, optional): The index of the layer for which to calculate the NEAR score.
                                     If None, calculate the NEAR score for the whole model.
        repetitions (int, optional): Number of repetitions to compute average score. Default is 1.

    Returns:
        float: The average NEAR score.
    """
    if isinstance(model, nn.Sequential) and hasattr(model[1], 'is_decoder') and model[1].is_decoder: # for tnb101 encoder+decoder network
        model = model[0]
    scores = []
    for _ in range(repetitions):
        scores.append(__get_near_score(model, dataloader, layer_index))
        model.apply(__reset_weights)
        
    return np.mean(scores)

