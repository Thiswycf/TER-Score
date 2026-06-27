import torch
import scipy
import numpy as np
from torch import nn
from collections import *
from utils_func import *
import heapq

def getFeatWithImportance(model, inputs):
    model.topo_forward(inputs)
    source, sink, edges = model.getTopo()
    
    nodeIn = defaultdict(list)
    nodeOut = defaultdict(list)
    dataName2data = {} # data name : data
    dataName2nodes = {} # data name : _from, _to

    for _from, _to, data in edges:
        nodeIn[_to].append(_from)
        nodeOut[_from].append(_to)
        dataName = f'{_from} => {_to}'
        assert dataName not in dataName2data, f'Repeat name: {dataName}'
        dataName2data[dataName] = data
        dataName2nodes[dataName] = _from, _to

    def edge_pagerank(graph, damping=0.85, max_iter=100, tol=1e-6):
        """
        Edge-centric PageRank
        :param graph: {u: [v1, v2, ...]} adjacency list
        """
        edges = [(u, v) for u, outs in graph.items() for v in outs]
        num_edges = len(edges)

        pr = {(u, v): 1 / num_edges for (u, v) in edges}

        for _ in range(max_iter):
            pr_new = {(u, v): (1 - damping) / num_edges for (u, v) in edges}

            # Iterate through nodes and distribute PageRank to outgoing edges
            for u in graph:
                out_edges = [(u, v) for v in graph[u]]
                if out_edges:
                    total_weight = len(out_edges)
                    for v in graph[u]:
                        w = 1.0 / total_weight
                        contrib = damping * sum(pr.get((x, u), 0) for x in graph if u in graph[x])
                        pr_new[(u, v)] += contrib * w

            delta = sum(abs(pr_new[e] - pr[e]) for e in edges)
            if delta < tol:
                break
            pr = pr_new

        return pr

    # Calculate PageRank scores for the forward graph
    pr_from_source = edge_pagerank(nodeOut)
    # Calculate PageRank scores for the reverse graph
    pr_to_sink = edge_pagerank(nodeIn)
    
    # Get maximum PageRank scores
    max_pr_from = max(pr_from_source.values())
    max_pr_to = max(pr_to_sink.values())
    
    if max_pr_from == 0 or max_pr_to == 0:
        raise Exception('PageRank score calculation error!')

    # Edge importance = (pr1/max_pr1) * (pr2/max_pr2)
    feats = []
    for dataName, org_data in dataName2data.items():
        if hasattr(org_data, 'importance'):
            continue
        dim = org_data.dim()
        if dim > 2:
            b,c,h,w = org_data.shape
            if h*w > 1024: # Use pooling at large resolutions
                org_data = torch.nn.functional.adaptive_avg_pool2d(org_data, (32, 32))
                h, w = 32, 32
            data = org_data.permute(0,2,3,1).contiguous().view(b,h*w,c)
        elif dim == 2: # Linear layers are not processed
            continue
        else:
            raise ValueError(f"Invalid dimension: {dim}")
        
        _from, _to = dataName2nodes[dataName]
        # Calculate edge importance
        org_data.importance = data.importance = pr_from_source[(_from, _to)] * pr_to_sink[(_to, _from)]
        data._from = _from
        data._to = _to
        if data.importance == 0:
            raise Exception(f'>> Importance couldn\'t be 0! Data\'s shape: {data.shape}')
        feats.append(data)

    # Importance normalization
    importance_sum = sum(fea.importance for fea in feats)
    for fea in feats:
        fea.importance /= importance_sum

    return feats

def compute_nas_score(model, inputs):
    if isinstance(model, nn.Sequential) and hasattr(model[1], 'is_decoder') and model[1].is_decoder: # for tnb101 encoder+decoder network
        model = model[0]
    device = torch.device('cuda:0')
    inputs = inputs.to(device)
    inputs = torch.randn_like(inputs)
    
    kaiming_normal_fanin_init(model)
    feats = getFeatWithImportance(model, inputs)
    
    scores = []
    for i, feat in enumerate(feats):
        if len(feat) == 0:
            continue
        def get_effective_rank(x):
            ############ 1.Covariance matrix ############
            if x.shape[1] < x.shape[2]: # modify
                x = x.transpose(2, 1)
            mean = x.mean(dim=[0,1], keepdim=True)
            std = x.std(dim=[0,1], keepdim=True)
            x = (x - mean) / (std + 1e-8)
            x = torch.bmm(x.transpose(2, 1), x) / (x.shape[1] - 1)
            x[torch.isnan(x)] = 0
            x[torch.isinf(x)] = 0
            ############################################

            ############# 2.Effective Rank #############
            try:
                s = torch.linalg.svdvals(x)
                s = s[~torch.isnan(s).any(dim=1)] # Remove rows containing NaN
            except Exception as e:
                print(f'{i}/{len(feats)} activation.shape = {feat.shape}')
                raise e
            s /= torch.sum(s, dim=1, keepdim=True)
            entropy = scipy.stats.entropy(s.detach().cpu(), axis=1)
            erank = torch.e ** entropy
            erank = np.nan_to_num(erank)
            ############################################

            return erank.mean()
        erank = get_effective_rank(feat)
        if erank != -1:
            scores.append(erank * feat.importance)

    torch.cuda.empty_cache()
    
    return sum(scores)