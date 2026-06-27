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

    # 使用 Dijkstra 算法计算最短路来确定节点重要性
    def dijkstra(start, nodeOut_dict):
        """
        使用 Dijkstra 算法计算从起点到所有节点的最短路
        :param start: 起点节点
        :param nodeOut_dict: 节点的出边字典
        :return: 最短路字典
        """
        dist = {node: float('inf') for node in set(nodeIn.keys()).union(set(nodeOut.keys()))}
        dist[start] = 0
        # 使用最小堆来优化最短路计算
        heap = []
        heapq.heappush(heap, (0, start))

        while heap:
            current_dist, min_node = heapq.heappop(heap)
            for neighbor in nodeOut_dict[min_node]:
                new_dist = current_dist + 1  # 边权重设为 1
                if new_dist < dist[neighbor]:
                    dist[neighbor] = new_dist
                    heapq.heappush(heap, (new_dist, neighbor))

        return dist

    # 计算从源点到所有节点的最短路
    dist_from_source = dijkstra(source, nodeOut)
    # 计算从所有节点到汇点的最短路（反向图）
    dist_to_sink = dijkstra(sink, nodeIn)
    # 计算源点到汇点的最短路
    max_dist = dist_from_source[sink]

    if max_dist == float('inf'):
        raise Exception('源点到汇点不存在路径！')

    # 边重要性 = 1 / ((dist_from_source[_from] + 1) * (dist_to_sink[_to] + 1))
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
        # 计算边重要性
        importance_from = 1 / (dist_from_source[_from] + 1)
        importance_to = 1 / (dist_to_sink[_to] + 1)
        org_data.importance = data.importance = importance_from * importance_to
        data._from = _from
        data._to = _to
        if data.importance == 0:
            raise Exception(f'>> Importance couldn\' t be 0! Data\' s shape: {data.shape}')
        feats.append(data)

    # importance normalization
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