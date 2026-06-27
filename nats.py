import os
import time 
import torch
import pickle
import random
import numpy as np
from tqdm import tqdm
from functools import lru_cache
from foresight.dataset import get_dataloaders
from xautodl.models import get_cell_based_tiny_net

import argparse
from scipy import stats
from nats_bench import create
from collections import defaultdict

# ZERO_METHODS = ['jacob_cov'] # NOTE random_input is IMPORTANT
DATA_INDEPENDENT_NMS = ['SynFlow', 'zen', 'flops', 'params', 'NASWOT', 'te_nas', 'MeCo', 'MeCo_opt', 'ER', 'TER', 'vkdnw']

# python nats.py --gpu 3 --nm ER --ds cifar10 & python nats.py --gpu 4 --nm ER+conn --ds cifar10 & python nats.py --gpu 5 --nm ER+dist --ds cifar10 & python nats.py --gpu 6 --nm ER+PR --ds cifar10 & python nats.py --gpu 0 --nm ER+deg --ds cifar10
def parse_arguments():
    parser = argparse.ArgumentParser(description='Zero-cost Metrics for NATS-Bench')
    parser.add_argument('--at', type=str, choices=['tss', 'sss'], default='tss', help='tss or sss (api type)')
    parser.add_argument('--bs', default=16, type=int, help='batch size')
    parser.add_argument('--ds', type=str, choices=['cifar10', 'cifar100', 'ImageNet16-120'], default='cifar10', help='dataset to use [cifar10, cifar100, ImageNet16-120] (dataset)')
    parser.add_argument('--gpu', type=int, default=None, help='GPU index to work on')
    parser.add_argument('--num_data_workers', type=int, default=2, help='number of workers for dataloaders')
    parser.add_argument('--seed', type=int, default=42, help='manual seed')
    parser.add_argument('--start', type=int, default=0, help='start index')
    parser.add_argument('--nm', type=str, default='all', help='zero-proxy method (nas_method)')
    parser.add_argument('--ri', action='store_true', help='inputs type of zero-proxy method (random inputs)')
    parser.add_argument('--result_path', type=str, default='Result/NATS', help='inputs type of zero-proxy method')
    parser.add_argument('--log_freq', type=int, default=50, help='log freqency')
    parser.add_argument('--cpt_corr', action='store_true', help='compute correlation (sp, kt)')
    parser.add_argument('--research', action='store_true', default=False, help='research mode')
    parser.add_argument('--tip', type=str, default=None, help='Tip of runing')
    parser.add_argument('--mode', type=str, choices=['performance', 'runtime'], default='performance', help='performance or runtime')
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
    target_metric = 'valid-acc' if args.mode == 'performance' else 'runtime'
    if args.mode not in ['performance', 'runtime']:
        raise ValueError(f'Invalid mode: {args.mode}')
    zero_method_dict[target_metric] = []

    if args.nm != 'all':
        ZERO_METHODS = args.nm.split(',')
    print(ZERO_METHODS)
    
    result_root = f'{args.result_path}/{args.at}/{args.ds}/{"+".join(ZERO_METHODS)}/bs{args.bs}'

    if args.at == 'tss':
        # api = create(f'/your_path/data/NATS-Bench/NATS-tss-v1_0-3ffb9-simple', args.at, fast_mode=True, verbose=False)
        api = create(f'/home/usr_name/data/NATS-Bench/NATS-tss-v1_0-3ffb9-simple', args.at, fast_mode=True, verbose=False)
    elif args.at == 'sss':
        # api = create(f'/your_path/data/NATS-Bench/NATS-sss-v1_0-50262-simple', args.at, fast_mode=True, verbose=False)
        api = create(f'/home/usr_name/data/NATS-Bench/NATS-tss-v1_0-3ffb9-simple', args.at, fast_mode=True, verbose=False)
    else:
        raise ValueError(f'Unkown api type: {args.at}')
    print(f'Call API TYPE ===> {args.at}')

    start = args.start
    end = 15625 if args.at == 'tss' else 32768


    @lru_cache(maxsize=15625)
    def get_metric(mode, index):
        if mode == 'performance':
            acc, _, _, _ = api.simulate_train_eval(index, dataset=args.ds, hp='200' if args.at == 'tss' else '90')
            # acc, _, _, _ = api.simulate_train_eval(index, dataset=args.ds, hp='12')

            # dataset = args.ds
            # dataset_candidates = ['cifar10-valid', 'cifar10', 'cifar100', 'ImageNet16-120']
            # assert dataset in dataset_candidates
            # api._prepare_info(index)
            # archresult = api.arch2infos_dict[index]['200']

            # if dataset == 'cifar10-valid':
            #     acc = archresult.get_metrics(dataset, 'x-valid', iepoch=None, is_random=False)['accuracy']
            # elif dataset == 'cifar10':
            #     acc = archresult.get_metrics(dataset, 'ori-test', iepoch=None, is_random=False)['accuracy']
            # else:
            #     acc = archresult.get_metrics(dataset, 'x-test', iepoch=None, is_random=False)['accuracy']

            return acc
        elif mode == 'runtime':
            _, _, runtime, _ = api.simulate_train_eval(index, dataset=args.ds, hp='200' if args.at == 'tss' else '90')
            # _, _, runtime, _ = api.simulate_train_eval(index, dataset=args.ds, hp='12')
            return runtime

    index_list = list(range(0, end))
    random.shuffle(index_list)
    timestamp = time.strftime("%y.%m.%d_%H:%M:%S", time.localtime())
    if args.tip is not None:
        result_root += f'/{args.tip}'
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

    total_start_time = time.time()
    for i in range(start, end):
        index = index_list[i]
        timestamp = time.strftime("[%y.%m.%d_%H:%M:%S]", time.localtime())
        # _log = f'{timestamp} ===> INDEX: {i} ∈ [{start}, {end}) === REAL INDEX: {index}\n'
        _log = f'{timestamp} ===> INDEX: {i} ∈  [{start}, {end})\n'
        config = api.get_net_config(index, args.ds)
        # print(config)
        # example:
        # tss: {'name': 'infer.tiny', 'C': 16, 'N': 5, 'arch_str': '|nor_conv_1x1~0|+|none~0|none~1|+|none~0|none~1|skip_connect~2|', 'num_classes': 10}
        # sss: {'name': 'infer.shape.tiny', 'channels': '16:24:8:40:56', 'genotype': '|nor_conv_3x3~0|+|nor_conv_3x3~0|nor_conv_3x3~1|+|skip_connect~0|nor_conv_3x3~1|nor_conv_3x3~2|', 'num_classes': 10}
        
        acc = get_metric(args.mode, index)
        zero_method_dict[target_metric].append((index, acc))
        index_dict[index] = [(target_metric, acc)]
        
        for method in ZERO_METHODS:
            network = get_cell_based_tiny_net(config)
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
            zero_method_dict[method].append((index, info))

            # if args.cpt_corr and (i - start + 1) % args.log_freq == 0:
            if (i - start + 1) % args.log_freq == 0:
                acc_arr = [a for _, a in zero_method_dict[target_metric]]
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

            index_dict[index].append((method, info))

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
            print(f'[GPU: {args.gpu}, NAS method: {args.nm}, API type: {args.at}, dataset: {args.ds}]')
            log(_log)
        

