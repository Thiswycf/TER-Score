import os
import time 
import torch
import pickle
import random
import numpy as np
from tqdm import tqdm
from functools import lru_cache
from foresight.models import nasbench2
from foresight.dataset import get_dataloaders

import argparse
from scipy import stats
from collections import defaultdict

# ZERO_METHODS = ['jacob_cov'] # NOTE random_input is IMPORTANT
DATA_INDEPENDENT_NMS = ['SynFlow', 'zen', 'flops', 'params', 'NASWOT', 'te_nas', 'MeCo', 'MeCo_opt', 'ER', 'TER', 'vkdnw']

def get_num_classes(args):
    return 100 if args.ds == 'cifar100' else 10 if args.ds == 'cifar10' else 120

# python nb201.py --gpu 3 --nm ER --ds cifar10
def parse_arguments():
    parser = argparse.ArgumentParser(description='Zero-cost Metrics for NATS-Bench')
    parser.add_argument('--bs', default=16, type=int, help='batch size')
    parser.add_argument('--ds', type=str, choices=['cifar10', 'cifar100', 'ImageNet16-120'], default='cifar10', help='dataset to use [cifar10, cifar100, ImageNet16-120] (dataset)')
    parser.add_argument('--gpu', type=int, default=None, help='GPU index to work on')
    parser.add_argument('--num_data_workers', type=int, default=2, help='number of workers for dataloaders')
    parser.add_argument('--seed', type=int, default=42, help='manual seed')
    parser.add_argument('--nm', type=str, default='all', help='zero-proxy method (nas_method)')
    parser.add_argument('--ri', action='store_true', help='inputs type of zero-proxy method (random inputs)')
    parser.add_argument('--result_path', type=str, default='Result/nb201', help='save path')
    parser.add_argument('--log_freq', type=int, default=50, help='log freqency')
    parser.add_argument('--cpt_corr', action='store_true', help='compute correlation (sp, kt)')
    parser.add_argument('--research', action='store_true', default=False, help='research mode')
    args = parser.parse_args()
    if args.gpu is None:
        os.environ["CUDA_VISIBLE_DEVICES"] = '0'
        args.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
        args.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    return args

def parse_second_to_format(sec: float):
    sec = int(sec)
    hours = int(sec // 3600)
    minutes = int((sec % 3600) // 60)
    seconds = int(sec % 60)
    
    time_str = ""
    if hours > 0:
        time_str += f"{hours} h "
    if minutes > 0 or hours > 0:
        time_str += f"{minutes} min "
    time_str += f"{seconds} s"
    
    return time_str

def get_random_inputs(train_loader_list, args):
    batch_idx = random.randint(0, len(train_loader_list) - 1)
    inputs = train_loader_list[batch_idx][0].to(args.device)
    return inputs

if __name__ == '__main__':
    args = parse_arguments()

    random.seed(args.seed)
    np.random.seed(args.seed)
    os.environ['PYTHONHASHSEED'] = str(args.seed)
    torch.manual_seed(args.seed) 
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    zero_method_dict, index_dict = {}, {} # A dictionary with zero-cost proxy and index as key
    zero_method_dict['valid-acc'] = []

    if args.nm != 'all':
        ZERO_METHODS = args.nm.split(',')
    print(ZERO_METHODS)
    
    result_root = f'{args.result_path}/{args.ds}/{"+".join(ZERO_METHODS)}/bs{args.bs}'

    from nas_201_api import NASBench201API as API
    api = API('/home/usr_name/data/nasbench201/NAS-Bench-201-v1_0-e61699.pth', verbose=False)
    # api = API('/your_path/data/nasbench201/NAS-Bench-201-v1_0-e61699.pth', verbose=False)

    @lru_cache(maxsize=15625)
    def get_metric(index):
        # info = api.get_more_info(index, 'cifar10-valid' if args.ds=='cifar10' else args.ds, iepoch=None, hp='200', is_random=False)
        # return info['test-accuracy']
        archresult = api.arch2infos_dict[index]['200']
        dataset = args.ds
        if dataset == 'cifar10-valid':
            acc = archresult.get_metrics(dataset, 'x-valid', iepoch=None, is_random=False)['accuracy']
        elif dataset == 'cifar10':
            acc = archresult.get_metrics(dataset, 'ori-test', iepoch=None, is_random=False)['accuracy']
        else:
            acc = archresult.get_metrics(dataset, 'x-test', iepoch=None, is_random=False)['accuracy']
        flops = archresult.get_compute_costs(dataset)['flops']
        params = archresult.get_compute_costs(dataset)['params']
        return acc

    timestamp = time.strftime("%y.%m.%d_%H:%M:%S", time.localtime())
    result_root += f'/{timestamp}'
    zero_method_path = f'{result_root}/zero_method_dict.pkl'
    index_dict_path = f'{result_root}/index_dict.pkl'
    
    def log(txt):
        os.makedirs(result_root, exist_ok=True)
        with open(f'{result_root}/log.txt', 'a') as file:
            print(txt, file=file)
            print(txt)
            
    log(f'Namespace: {args}')

    train_loader, val_loader = get_dataloaders(args.bs, args.bs, args.ds, args.num_data_workers)
    train_loader_list = list(train_loader)
    INPUTS = get_random_inputs(train_loader_list, args)

    start, end = 0, 15625
    max_acc = 0
    total_start_time = time.time()
    for i, arch_str in enumerate(api):
        timestamp = time.strftime("[%y.%m.%d_%H:%M:%S]", time.localtime())
        _log = f'{timestamp} ===> INDEX: {i} ∈  [0, 15625)\n'
        acc = get_metric(i)
        zero_method_dict['valid-acc'].append((i, acc))
        index_dict[i] = [('valid-acc', acc)]
        max_acc = max(max_acc, acc)
        _log += f'max-acc: {max_acc:.2f}%\n'
        
        for method in ZERO_METHODS:
            network = nasbench2.get_model_from_arch_str(arch_str, get_num_classes(args))
            network.to(args.device)

            if args.research:
                module_name = f"ZeroShotProxy.research.compute_{method}_score"
            else:
                module_name = f"ZeroShotProxy.compute_{method}_score"
            compute_nas_score = __import__(module_name, fromlist=["compute_nas_score"]).compute_nas_score
            
            method_start_time = time.time()
            if 'near'!= method and 'zico'!=method:
                inputs = get_random_inputs(train_loader_list, args) if args.ri else INPUTS
            else:
                inputs = []
                for batchid, batch in enumerate(train_loader):
                    if batchid == 2:
                        break
                    if isinstance(batch[1], int):
                        batch[1] = torch.tensor(batch[1])
                    datax, datay = batch[0].cuda(), batch[1].cuda()
                    inputs.append([datax, datay])
            if method in DATA_INDEPENDENT_NMS:
                inputs = torch.rand_like(inputs)
            info = compute_nas_score(network, inputs)
            del network
            method_end_time = time.time()

            if method not in zero_method_dict:
                zero_method_dict[method] = []
            zero_method_dict[method].append((i, info))

            if (i + 1) % args.log_freq == 0:
                acc_arr = [a for _, a in zero_method_dict['valid-acc']]
                method_dict = defaultdict(list)
                for _, m in zero_method_dict[method]:
                    if isinstance(m, dict):
                        for name, v in m.items():
                            method_dict[f'{method}-{name}'].append(v)
                    else:
                        method_dict[method].append(m)
                for name, method_arr in method_dict.items():
                    sp_corr = stats.spearmanr(acc_arr, method_arr, nan_policy='omit')[0]
                    kt_corr = stats.kendalltau(acc_arr, method_arr, nan_policy='omit')[0]
                    _log += f'{name:<20} cost {method_end_time - method_start_time:.2f} s, sp {sp_corr:.3f}, kt {kt_corr:.3f}\n'
                # 如果单个代理返回的是字典，进行非线性聚合
                if isinstance(zero_method_dict[method][0][1], dict):
                    # 初始化聚合得分列表
                    aggregated_scores = [0] * len(acc_arr)
                    for _, method_arr in method_dict.items():
                        method_arr = [(a, i) for i, a in enumerate(method_arr)]
                        method_arr.sort()
                        for rank, (_, idx) in enumerate(method_arr):
                            aggregated_scores[idx] += np.log(rank + 1)
                    
                    # 计算聚合得分与目标指标的相关性
                    sp_corr = stats.spearmanr(acc_arr, aggregated_scores, nan_policy='omit')[0]
                    kt_corr = stats.kendalltau(acc_arr, aggregated_scores, nan_policy='omit')[0]
                    _log += f'{method:<20} cost {method_end_time - method_start_time:.2f} s, sp {sp_corr:.3f}, kt {kt_corr:.3f}\n'

            index_dict[i].append((method, info))

        # save zero_method_dict
        os.makedirs(os.path.dirname(zero_method_path), exist_ok=True)
        with open(zero_method_path, 'wb') as f:
            pickle.dump(zero_method_dict, f)
            
        # save index_dict
        os.makedirs(os.path.dirname(index_dict_path), exist_ok=True)
        with open(index_dict_path, 'wb') as f:
            pickle.dump(index_dict, f)
        
        total_end_time = time.time()
        _log += f'Current cost {parse_second_to_format(total_end_time - total_start_time)}.\nFuture cost {parse_second_to_format((total_end_time - total_start_time) / (i - start + 1) * (end - i - 1))}.\n'

        if (i + 1) % args.log_freq == 0:
            print(f'[GPU: {args.gpu}, NAS method: {args.nm}, dataset: {args.ds}]')
            log(_log)
        

