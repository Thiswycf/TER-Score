import os
import time 
import torch
import pickle
import random
import numpy as np
from functools import lru_cache

import argparse
from scipy import stats
from collections import defaultdict


# ['jacob_cov'] # NOTE random_input is IMPORTANT
LOADER_NMS = ['near', 'zico']
DATA_INDEPENDENT_NMS = ['SynFlow', 'zen', 'flops', 'params', 'NASWOT', 'te_nas', 'MeCo', 'MeCo_opt', 'ER', 'TER', 'vkdnw']

def parse_arguments():
    parser = argparse.ArgumentParser(description='Zero-cost Metrics for TranNAS-Bench-101')
    parser.add_argument('--ss', type=str, choices=['micro', 'macro'], default='micro', help='search space')
    parser.add_argument('--bs', default=16, type=int, help='batch size')
    parser.add_argument('--ds', type=str, choices=['jigsaw', 'class_object', 'class_scene', 'autoencoder', 'segmentsemantic', 'normal', 'room_layout'], default='class_object', help='dataset')
    parser.add_argument('--gpu', type=int, default=None, help='GPU index to work on')
    parser.add_argument('--num_data_workers', type=int, default=2, help='number of workers for dataloaders')
    parser.add_argument('--seed', type=int, default=42, help='manual seed')
    parser.add_argument('--start', type=int, default=0, help='start index')
    parser.add_argument('--nm', type=str, default='ud', help='zero-proxy method (nas_method)') 
    parser.add_argument('--ri', action='store_true', help='inputs type of zero-proxy method (random inputs)')
    parser.add_argument('--result_path', type=str, default='Result/TNB101', help='inputs type of zero-proxy method')
    parser.add_argument('--log_freq', type=int, default=50, help='log freqency')
    parser.add_argument('--cpt_corr', action='store_true', help='compute correlation (sp, kt)')
    parser.add_argument('--tip', type=str, default=None, help='Tip of runing')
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
    inputs = train_loader_list[batch_idx]['image'].to(args.device)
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
    task2metric = {
        'class_scene': 'test_top1',
        'class_object': 'test_top1',
        'room_layout': 'test_neg_loss',
        'jigsaw': 'test_top1',
        'segmentsemantic': 'test_mIoU',
        'normal': 'test_ssim',
        'autoencoder': 'test_ssim',
    }
    target_metric = task2metric[args.ds]
    zero_method_dict[target_metric] = []
    
    result_root = f'{args.result_path}/{args.ss}/{args.ds}/{args.nm}'

    from SearchSpace.TNB_SearchSpace.api import TransNASBenchAPI as API
    from SearchSpace.TNB_SearchSpace.models.net_infer.net_macro import MacroNet as Network
    from SearchSpace.TNB_SearchSpace.data.taskonomy_dataset import get_train_test_loaders_cfg_lossMode
    # path2nas_bench_file = "/your_path/data/TranNASBench101/transnas-bench_v10141024.pth"
    path2nas_bench_file = "/home/usr_name/data/TranNASBench101/transnas-bench_v10141024.pth"
    api = API(path2nas_bench_file)

    train_loader, test_loader, cfg, loss_mode = get_train_test_loaders_cfg_lossMode(args)
    print(">>> API & Dataset has been loaded.")
    input_dim, target_dim = cfg['input_dim'], cfg['target_dim']
    if args.nm not in LOADER_NMS:
        # INPUTS = torch.randn(args.bs, 3, *input_dim, device = args.device) # for data-independence
        if args.nm not in DATA_INDEPENDENT_NMS:
            get_list_start_time = time.time()
            train_loader_list = list(train_loader)
            print(f">>> Got train loader list, its length is {len(train_loader_list)}, cost {parse_second_to_format(time.time() - get_list_start_time)} .")
            INPUTS = get_random_inputs(train_loader_list, args)
        else:
            INPUTS = torch.randn(args.bs, 3, *input_dim, device = args.device) # for data-independence
    else:
        DATA_ARRAY = []
        for batchid, batch in enumerate(train_loader):
            if batchid == 2:
                break
            if isinstance(batch['label'], int):
                batch['label'] = torch.tensor(batch['label'])
            datax, datay = batch['image'].cuda(), batch['label'].cuda()
            DATA_ARRAY.append([datax, datay])
        INPUTS = DATA_ARRAY[0][0]
    decoder_input_dim = None

    start = args.start
    end = len(api.all_arch_dict[args.ss])

    @lru_cache(maxsize=4096)
    def get_metric(xarch):
        return api.get_single_metric(xarch, args.ds, target_metric)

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

    total_start_time = time.time()
    for i in range(start, end):
        index = index_list[i]
        if args.ss == 'micro':
            index += len(api.all_arch_dict['macro'])

        timestamp = time.strftime("[%y.%m.%d_%H:%M:%S]", time.localtime())
        _log = f'{timestamp} ===> INDEX: {i} ∈  [{start}, {end})\n'
        arch = api.index2arch(index)
        zero_method_dict[target_metric].append((index, get_metric(arch)))
        index_dict[index] = [(target_metric, get_metric(arch))]
        
        method = args.nm
        try:
            # GAP + Linear
            network = Network(arch, input_dim=input_dim, num_classes=target_dim).to(args.device)
        except:
            encoder = Network(arch, input_dim=input_dim, structure='backbone').to(args.device)
            # Conv + Deconv
            # Since the number of downsampling channels and the size of feature maps of macro are uncertain, they need to be updated frequently; while micro can be updated once.
            if args.ss == 'macro' or decoder_input_dim is None:
                encoder_output = encoder(INPUTS)
                encoder = Network(arch, input_dim=input_dim, structure='backbone').to(args.device) # A brand new model that has never been run
                # print(f'>>> encoder_output shape: {encoder_output.shape}')
                decoder_input_dim = encoder_output.shape[1:]
                assert encoder_output.dim() == 4, f'Invalid encoder_output dim: {encoder_output.dim()}'
                from SearchSpace.TNB_SearchSpace.models.task_models.decoder import GenerativeDecoder
                decoder = GenerativeDecoder(decoder_input_dim, target_dim=target_dim, target_num_channel=(1 if args.ds=='segmentsemantic' else 3)).to(args.device)
                decoder_output = decoder(encoder_output)
                # print(f'>>> decoder_output shape: {decoder_output.shape}')
                assert decoder_output.shape[2:] == target_dim

                decoder.is_decoder = True
                # for param in decoder.parameters():
                #     param.requires_grad = False
            
            network = torch.nn.Sequential(encoder, decoder)
        module_name = f"ZeroShotProxy.compute_{method}_score"
        compute_nas_score = __import__(module_name, fromlist=["compute_nas_score"]).compute_nas_score

        method_start_time = time.time()
        if 'near'!= method and 'zico'!=method:
            try:
                inputs = get_random_inputs(train_loader_list, args) if args.ri else INPUTS
                # inputs = INPUTS # for debug
            except:
                inputs = torch.randn(args.bs, 3, *input_dim, device = args.device) # for data-independence
        else:
            if args.ri:
                inputs = []
                for batchid, batch in enumerate(train_loader):
                    if batchid == 2:
                        break
                    if isinstance(batch['label'], int):
                        batch['label'] = torch.tensor(batch['label'])
                    datax, datay = batch['image'].cuda(), batch['label'].cuda()
                    inputs.append([datax, datay])
            else:
                inputs = DATA_ARRAY
        try:
            info = compute_nas_score(network, inputs, loss_mode=loss_mode)
        except:
            info = compute_nas_score(network, inputs)
            
        del network
        torch.cuda.empty_cache()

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
            print(f'[GPU: {args.gpu}, NAS method: {args.nm}, Search Space: {args.ss}, dataset: {args.ds}]')
            log(_log)
        

