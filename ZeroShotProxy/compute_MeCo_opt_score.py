import numpy as np
import torch
import warnings
warnings.filterwarnings("ignore", category=UserWarning)

def get_score(model, inputs, sample_number=8):
    device = inputs.device

    result_list = []
    inputs = torch.rand_like(inputs)
    model.to(device)
    def forward_hook(module, inp, out):
        if isinstance(out, tuple): # for 201 network
            out = out[0]
        fea = out[0].detach()
        org_channel = fea.shape[0]
        if org_channel == 1:
            return
        if sample_number < org_channel:
            sampled_indices = torch.randperm(org_channel)[:sample_number]
            fea = fea[sampled_indices]
        fea = fea.reshape(fea.shape[0], -1)
        corr = torch.corrcoef(fea)
        corr[torch.isnan(corr)] = 0
        corr[torch.isinf(corr)] = 0
        values = torch.linalg.eig(corr)[0]
        # result = np.real(np.min(values)) / np.real(np.max(values))
        result = torch.min(torch.real(values)) * (org_channel / sample_number if sample_number < org_channel else 1)
        result_list.append(result)

    for _, modules in model.named_modules():
        modules.register_forward_hook(forward_hook)

    model(inputs)
    results = torch.tensor(result_list)
    results = results[torch.logical_not(torch.isnan(results))]
    v = torch.sum(results)
    result_list.clear()
    return v.item()


def compute_nas_score(model, inputs):
    # Compute gradients (but don't apply them)
    model.zero_grad()

    try:
        meco = get_score(model, inputs)
    except Exception as e:
        print(f'>>> : {e}')
        raise e
    return meco