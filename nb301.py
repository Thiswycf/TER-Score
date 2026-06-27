import os
import time 
import pickle
import random
import torch
import numpy as np
from foresight.dataset import get_dataloaders

# os.environ["CUDA_DEVICE_ORDER"]="PCI_BUS_ID"

import argparse
from scipy import stats
from collections import defaultdict

# ZERO_METHODS = ['jacob_cov'] # NOTE random_input is IMPORTANT


def parse_arguments():
    parser = argparse.ArgumentParser(description='Zero-cost Metrics for NASBench301')
    parser.add_argument('--N', type=int, default=10000, help='Number of arch sampled from Darts search space.')
    parser.add_argument('--bs', default=16, type=int, help='batch size')
    parser.add_argument('--gpu', type=int, default=None, help='GPU index to work on')
    parser.add_argument('--lowest_acc', type=float, default=0., help='lowest acc')
    parser.add_argument('--num_data_workers', type=int, default=2, help='number of workers for dataloaders')
    parser.add_argument('--seed', type=int, default=42, help='manual seed')
    parser.add_argument('--start', type=int, default=0, help='start index')
    parser.add_argument('--nm', type=str, default='ER+PR', help='zero-proxy method (nas_method)')
    parser.add_argument('--ri', action='store_true', help='inputs type of zero-proxy method (random inputs)')
    parser.add_argument('--result_path', type=str, default='Result/nb301', help='inputs type of zero-proxy method')
    parser.add_argument('--log_freq', type=int, default=50, help='log freqency')
    parser.add_argument('--cpt_corr', action='store_true', help='compute correlation (sp, kt)')
    parser.add_argument('--research', action='store_true', default=False, help='research mode')
    parser.add_argument('--tip', type=str, default=None, help='Tip of runing')
    parser.add_argument('--mode', type=str, choices=['performance', 'runtime'], default='performance', help='mode of nasbench301')
    parser.add_argument('--abation_study', action='store_true', help='ablation study mode')
    parser.add_argument('--data_reliance', action='store_true', help='use cifar-10 data if on else random data')
    args = parser.parse_args()
    
    if args.gpu is None:
        os.environ["CUDA_VISIBLE_DEVICES"] = '0'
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
    
    from SearchSpace.NB301_DARTS_SearchSpace.api import API # `import nasbench301` causes `os.environ` to become invalid and needs to be called later.
    from SearchSpace.NB301_DARTS_SearchSpace.network import Network

    random.seed(args.seed)
    np.random.seed(args.seed)
    os.environ['PYTHONHASHSEED'] = str(args.seed)
    torch.manual_seed(args.seed) 
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    zero_method_dict, index_dict = {}, {} # A dictionary with zero-cost proxy and index as key
    target_metric_name = 'valid-acc' if args.mode == 'performance' else 'runtime'
    if args.mode not in ['performance', 'runtime']:
        raise ValueError(f'Invalid mode: {args.mode}')
    zero_method_dict[target_metric_name] = []

    if args.nm != 'all':
        ZERO_METHODS = args.nm.split(',')
    print(ZERO_METHODS)

    result_root = f'{args.result_path}/{"+".join(ZERO_METHODS)}'
    if args.abation_study:
        result_root += f'/abation_study/{"cifar-10 input" if args.data_reliance else "random input"}/bs{args.bs}/seed{args.seed}'

    api = API(args.N, args.result_path, args.mode, lowest_acc=args.lowest_acc)

    start = args.start
    end = args.N

    timestamp = time.strftime("%y.%m.%d_%H:%M:%S", time.localtime())
    if args.tip is not None:
        result_root += f'/{args.tip}'
    result_root += f'/{timestamp}'
    os.makedirs(result_root, exist_ok=True)
    zero_method_path = f'{result_root}/zero_method_dict.pkl'
    index_dict_path = f'{result_root}/index_dict.pkl'
    
    def log(txt):
        with open(f'{result_root}/log.txt', 'a') as file:
            print(txt, file=file)
            print(txt)

    log(f'Namespace: {args}')

    train_loader, val_loader = get_dataloaders(args.bs, args.bs, 'cifar10', args.num_data_workers)
    
    train_loader_list = list(train_loader)
    INPUTS = get_random_inputs(train_loader_list, args)

    total_start_time = time.time()
    for i in range(start, end):
        timestamp = time.strftime("[%y.%m.%d_%H:%M:%S]", time.localtime())
        # _log = f'{timestamp} ===> INDEX: {i} ∈ [{start}, {end}) === REAL INDEX: {index}\n'
        _log = f'{timestamp} ===> INDEX: {i} ∈  [{start}, {end})\n'

        target_metric, genotype = api.acc_genotypes[i] if args.mode == 'performance' else api.rt_genotypes[i]
        zero_method_dict[target_metric_name].append((i, target_metric))
        index_dict[i] = [(target_metric_name, target_metric)]
        
        for method in ZERO_METHODS:
            network = Network(C_init=3, num_classes=10, layers=8, genotype=genotype)
            network = network.to(torch.device('cuda:0' if torch.cuda.is_available() else 'cpu'))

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
            if not isinstance(inputs, list):
                inputs = inputs if args.data_reliance else torch.randn_like(inputs)
            info = compute_nas_score(network, inputs)
            del network
            method_end_time = time.time()

            if method not in zero_method_dict:
                zero_method_dict[method] = []
            zero_method_dict[method].append((i, info))

            # if args.cpt_corr and (i - start + 1) % args.log_freq == 0:
            if (i - start + 1) % args.log_freq == 0:
                acc_arr = [a for _, a in zero_method_dict[target_metric_name]]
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

        if (i - start + 1) % args.log_freq == 0:
            log(_log)
        

