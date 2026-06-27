import os, sys

from torch.func import functional_call
from torch.func import jacrev, vmap

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from torch import nn
import gc

from utils_func import kaiming_normal_fanin_init


def cholesky_covariance(output):

    # Cholesky decomposition of covariance matrix (notation from Theorem 1 in ____s://sci-hub.se/10.2307/2345957)
    alpha = torch.tensor(0.05, dtype=torch.float16, device=output.device)
    prob = torch.nn.functional.softmax(output, dim=1) * (1 - alpha) + alpha / output.shape[1]
    q = torch.ones_like(prob) - torch.cumsum(prob, dim=1)
    q[:, -1] = torch.zeros_like(q[:, -1])
    q_shift = torch.roll(q, shifts=1, dims=1)
    q_shift[:, 0] = torch.ones_like(q_shift[:, 0])
    d = torch.sqrt(prob * q / q_shift)

    L = -torch.matmul(torch.unsqueeze(prob, dim=2), 1 / torch.transpose(torch.unsqueeze(q, dim=2), dim0=1, dim1=2))
    L = torch.nan_to_num(L, neginf=0.)
    L = L * (1 - torch.eye(L.shape[1], device=output.device, dtype=output.dtype).repeat(L.shape[0], 1, 1)) + \
        torch.eye(L.shape[1], device=output.device, dtype=output.dtype).repeat(L.shape[0], 1,
                                                                               1)  # replace diagonal elements by 1.
    L = L * (1 - torch.triu(torch.ones(L.shape[1], L.shape[2], device=output.device, dtype=output.dtype),
                            diagonal=1).repeat(L.shape[0], 1, 1))  # replace upper diagonal by 0
    L = torch.matmul(L, torch.diag_embed(d))  # multiply columns

    # Test
    cov_true = torch.diag_embed(prob) - torch.matmul(torch.unsqueeze(prob, dim=2),
                                                     torch.transpose(torch.unsqueeze(prob, dim=2), dim0=1, dim1=2))
    cov_cholesky = torch.matmul(L, torch.transpose(L, dim0=1, dim1=2))

    max_error = torch.abs(cov_true - cov_cholesky).max().item()
    if max_error > 1.0e-3:
        print(f'Cholesky decomposition back-test error with max error {max_error}')

    return L.detach()


def get_jacobian_index(model, input, p_count, params_grad_len):
    # print(f'p_count={p_count}, params_grad_len={params_grad_len}')
    model.zero_grad()

    indices = [
        torch.linspace(0, len(v.flatten()) - 1, steps=int(p_count)).long().to(v.device).tolist()
        for _, v in model.named_parameters()
    ]

    # print(f'indices: {[len(i) for i in indices]}')

    params_grad = {
        k: v.flatten()[param_idx].detach()
        for param_idx, (k, v) in zip(indices, model.named_parameters())
    }
    buffers = {k: v.detach() for k, v in model.named_buffers()}

    if params_grad_len > 0:
        params_grad = dict(list(params_grad.items())[0:params_grad_len])
    else:
        params_grad = dict(list(params_grad.items())[0:(len(params_grad) // -params_grad_len)])

    # print(f'params_grad length: {len(params_grad)}')

    def jacobian_sample(sample):
        def compute_prediction(params_grad_tmp):
            params = {k: v.detach() for k, v in model.named_parameters()}
            for param_idx, (k, v) in zip(indices, params_grad_tmp.items()):
                param_shape = params[k].shape
                param = params[k].flatten()
                param[param_idx] = v
                params[k] = param.reshape(param_shape)

            func_call = functional_call(model, (params, buffers), (sample.unsqueeze(0),))
            if isinstance(func_call, tuple):
                squ = func_call[1].squeeze(0)
            else:
                squ = func_call.squeeze(0)
            # print('squ.shape==>', squ.shape)
            return squ

        return jacrev(compute_prediction)(params_grad)

    # print('input.shape==>', input.shape)
    jacobian_dict = vmap(jacobian_sample)(input) # Only for image classification task!

    ret = torch.cat([torch.flatten(v, start_dim=2, end_dim=-1) for v in jacobian_dict.values()], dim=2)

    # print(f'ret shape: {ret.shape}') # N, num_classes, x

    return ret.detach()


def get_fisher(model, input, use_logits=True, params_grad_len=256, p=0.):
    model.eval()

    jacobian = get_jacobian_index(model, input, p, params_grad_len)
    if not use_logits:
        output = model(input)
        if isinstance(output, tuple):
            jacobian = torch.matmul(cholesky_covariance(output[1]), jacobian).detach()
        else: # for tnb101 network
            jacobian = torch.matmul(cholesky_covariance(output), jacobian).detach()

    fisher = torch.mean(torch.matmul(torch.transpose(jacobian, dim0=1, dim1=2), jacobian), dim=0).detach()

    del jacobian
    gc.collect()
    torch.cuda.empty_cache()

    return fisher


def compute_nas_score(model, inputs, params_grad_len=128, p=10.):
    if isinstance(model, nn.Sequential) and hasattr(model[1], 'is_decoder') and model[1].is_decoder: # for tnb101 encoder+decoder network
        model = model[0]
    model.train()
    model.cuda()
    info = {}

    kaiming_normal_fanin_init(model)

    inputs = torch.rand_like(inputs)

    # print(f'inputs shape: {inputs.shape}')
    fisher_prob = get_fisher(model, inputs, use_logits=False, params_grad_len=params_grad_len, p=p)

    # print(f'fisher_prob shape: {fisher_prob.shape}')
    try:
        lambdas = torch.svd(fisher_prob).S.detach()
    except RuntimeError as e:
        if ("CUDA error: an illegal memory access was encountered" in str(e)) or isinstance(e, torch._C._LinAlgError):
            print(e)
            lambdas = torch.zeros((2,), device=fisher_prob.device)
        else:
            raise  # re-raise the exception if it's not the specific RuntimeError you want to catch

    # Dimenson
    info['vkdnw_dim'] = float(len(list(model.named_parameters())))

    # Eigenvectors
    quantiles = torch.quantile(lambdas, torch.arange(0.1, 1., 0.1, device=lambdas.device))
    temp = quantiles / (torch.linalg.norm(quantiles, ord=1, keepdim=False).item() + 1e-10)
    info.update({'vkdnw_entropy': -(temp * torch.log(temp + 1e-10)).sum().cpu().numpy().item()})
    # return info

    Single = info['vkdnw_dim'] + info['vkdnw_entropy']
    from ZeroShotProxy.compute_jacob_cov_score import compute_nas_score as get_jacob_cov
    Jacov = get_jacob_cov(model, inputs)
    from ZeroShotProxy.compute_az_nas_score import compute_nas_score as get_az_score
    az_dict = get_az_score(model, inputs)
    Expressivity = az_dict['expressivity']
    Trainability = az_dict['trainability']
    FLOPs = az_dict['complexity']
    return {'Single': Single, 'Jacov': Jacov, 'Expressivity': Expressivity, 'Trainability': Trainability, 'FLOPs': FLOPs}
