import os
import time
import torch
import random
import pickle
import argparse
import numpy as np
from threading import Lock
from collections import defaultdict

from SearchSpace import SearchSpace
from foresight.dataset import get_dataloaders

import seaborn as sns
import matplotlib.pyplot as plt

LOADER_NMS = ['near', 'zico']
DATA_INDEPENDENT_NMS = ['SynFlow', 'zen', 'flops', 'params', 'NASWOT', 'te_nas', 'ER', 'TER']
CACHE_MAX_CAP = 32768

CACHE_DICT = {}
VISUAL_DICT = {}

# Thread-safe cache lock
CACHE_LOCK = Lock()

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

def parse_arguments():
    parser = argparse.ArgumentParser(description='Evolution Search for NAS')
    parser.add_argument('--ss', type=str, choices=['tss', 'sss', 'nb301', 'tnb101-macro', 'tnb101-micro'], default='nb301', help='Search Space to choose')
    parser.add_argument('--gpu', type=int, default=0, help='GPU index to work on')
    parser.add_argument('--nm', type=str, default='ER', help='zero-proxy method (nas_method)')
    parser.add_argument('--num_popu', default=500, type=int, help='Population size')
    parser.add_argument('--elite_ratio', type=float, default=0.1, help='Elite population / random individuals account for num_popu proportion')
    parser.add_argument('--mutat', type=float, default=0.1, help='Chromosome mutation probability per segment')
    parser.add_argument('--es_mutat_mode', type=str, choices=['crossover_mutation', 'mutation_only'], default='crossover_mutation', help='Evolution Search Mutation Mode to choose')
    parser.add_argument('--min_params', type=float, default=None, help='min params allowed')
    parser.add_argument('--max_params', type=float, default=None, help='max params allowed')
    parser.add_argument('--evo_max_iter', type=int, default=500, help='evolution max iteration')
    parser.add_argument('--seed', type=int, default=42, help='manual seed')
    parser.add_argument('--bs', type=int, default=16, help='batch size')
    parser.add_argument('--ds', type=str, default='cifar10', help='dataset')
    parser.add_argument('--num_data_workers', type=int, default=4, help='number of workers for dataloaders')
    parser.add_argument('--ri', action='store_true', help='inputs type of zero-proxy method (random inputs)')
    parser.add_argument('--log_freq', type=int, default=50, help='log freqency')
    args = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    args.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    return args

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    torch.manual_seed(seed) 
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def get_random_inputs(train_loader_list, args):
    batch_idx = random.randint(0, len(train_loader_list) - 1)
    inputs = train_loader_list[batch_idx][0].to(args.device)
    return inputs

def compute_zc_score(geno, ss, args):
    global CACHE_DICT, CACHE_LOCK
    with CACHE_LOCK:
        if geno in CACHE_DICT:
            return CACHE_DICT[geno]

    module_name = f"ZeroShotProxy.compute_{args.nm}_score"
    compute_nas_score = __import__(module_name, fromlist=["compute_nas_score"]).compute_nas_score
    model = ss.get_model(geno).to(args.device)
    if args.nm not in LOADER_NMS:
        inputs = get_random_inputs(args.train_loader_list, args) if args.ri else args.INPUTS
    else:
        if args.ri:
            inputs = []
            for batchid, batch in enumerate(args.train_loader):
                if batchid == 2:
                    break
                if isinstance(batch, dict):
                    if isinstance(batch['label'], int):
                        batch['label'] = torch.tensor(batch['label'])
                    datax, datay = batch['image'].cuda(), batch['label'].cuda()
                else:
                    if isinstance(batch[1], int):
                        batch[1] = torch.tensor(batch[1])
                    datax, datay = batch[0].cuda(), batch[1].cuda()
                inputs.append([datax, datay])
        else:
            inputs = args.DATA_ARRAY
    zc_score = compute_nas_score(model, inputs)

    assert isinstance(zc_score, float) or isinstance(zc_score, int) or isinstance(zc_score, dict), f'Unsupported zc_score type: {type(zc_score)}'
    if isinstance(zc_score, dict):
        for score in zc_score.values():
            assert isinstance(score, float) or isinstance(score, int), f'Unsupported zc_score type: {type(score)}'
    del model

    with CACHE_LOCK:
        CACHE_DICT[geno] = zc_score
        if len(CACHE_DICT) > CACHE_MAX_CAP:
            keys = random.sample(list(CACHE_DICT.keys()), CACHE_MAX_CAP)
            CACHE_DICT = {k: CACHE_DICT[k] for k in keys}
    return zc_score

def visualization(length, save_dir, args, convergence_sign):
    # Set the drawing style
    sns.set_theme(style="whitegrid", palette="Set2", font_scale=1.1)

    fig, ax1 = plt.subplots(figsize=(12, 7))
    iterations = np.arange(length)

    # Get precomputed data from the global dictionary
    zc_min, zc_max, zc_mean, zc_std = zip(*[VISUAL_DICT[f"{i}-zc"] for i in iterations])
    gt_min, gt_max, gt_mean, gt_std = zip(*[VISUAL_DICT[f"{i}-gt"] for i in iterations])

    # ---------- ZC Score axis ----------
    ax1.set_xlabel('Iteration', fontsize=14, fontweight='bold')
    ax1.set_ylabel('ZC Score', color='tab:blue', fontsize=14, fontweight='bold')

    # # draw min/max range
    # ax1.fill_between(iterations, zc_min, zc_max,
    #                  color='tab:blue', alpha=0.1,
    #                  label='ZC Score Range')
    # ax1.plot(iterations, zc_max, linestyle='-', linewidth=1.5,
    #          marker='o', markersize=4, alpha=0.6, label='ZC Max')
    # ax1.plot(iterations, zc_min, linestyle='--', linewidth=1.5,
    #          marker='s', markersize=4, alpha=0.6, label='ZC Min')

    # draw mean ± std range
    ax1.plot(iterations, zc_mean, linestyle='-.', linewidth=2,
             marker='^', markersize=6, label='ZC Mean', color='tab:blue')
    ax1.fill_between(iterations,
                     np.array(zc_mean) - np.array(zc_std),
                     np.array(zc_mean) + np.array(zc_std),
                     color='tab:blue', alpha=0.2,
                     hatch='//', edgecolor='tab:blue', linewidth=0,
                     label='ZC Mean ± Std')

    ax1.tick_params(axis='y', labelcolor='tab:blue')

    # set x-axis ticks and grid
    ax1.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
    ax1.grid(which='major', linestyle='--', alpha=0.3)

    # ---------- Ground Truth axis ----------
    ax2 = ax1.twinx()
    ax2.set_ylabel('Ground Truth (%)', color='tab:red', fontsize=14, fontweight='bold')

    # # draw min/max range
    # ax2.fill_between(iterations, gt_min, gt_max,
    #                  color='tab:red', alpha=0.1,
    #                  label='GT Range')
    # ax2.plot(iterations, gt_max, linestyle='-', linewidth=1.5,
    #          marker='o', markersize=4, alpha=0.6, color='tab:red', label='GT Max')
    # ax2.plot(iterations, gt_min, linestyle='--', linewidth=1.5,
    #          marker='s', markersize=4, alpha=0.6, color='tab:red', label='GT Min')

    # draw mean ± std range
    ax2.plot(iterations, gt_mean, linestyle='-.', linewidth=2,
             marker='v', markersize=6, color='tab:red', label='GT Mean')
    ax2.fill_between(iterations,
                     np.array(gt_mean) - np.array(gt_std),
                     np.array(gt_mean) + np.array(gt_std),
                     color='tab:red', alpha=0.2,
                     hatch='..', edgecolor='tab:red', linewidth=0,
                     label='GT Mean ± Std')

    ax2.tick_params(axis='y', labelcolor='tab:red')

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    legend = ax1.legend(lines1 + lines2, labels1 + labels2,
                        loc='upper center', bbox_to_anchor=(0.5, -0.12),
                        ncol=4, frameon=True, fontsize=12)
    legend.get_frame().set_edgecolor('gray')
    legend.get_frame().set_alpha(0.9)

    plt.title(f'Evolution Progress{"." if convergence_sign else ""} - [ZC proxy: {args.nm}, NUM POPU: {args.num_popu}]',
              fontsize=18, fontweight='bold', pad=20)
    plt.tight_layout(pad=2)

    plot_path = os.path.join(save_dir, 'visualization.png')
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.close(fig)

def evaluate_single_individual(individual, ss, args):
    """Evaluate a function for a single individual"""
    if not isinstance(individual, tuple):
        geno = individual
        zc_score = compute_zc_score(geno, ss, args)
        ground_truth = ss.get_ground_truth(geno)
        return (geno, zc_score, ground_truth)
    else:
        return individual

def evaluate_individuals(individual_list, ss, args):
    results = []
    for individual in individual_list:
        results.append(evaluate_single_individual(individual, ss, args))
    
    return results

def get_sorted_popu_list(popu_list):
    if isinstance(popu_list[0][1], dict):
        geno2scores = defaultdict(int)
        for name in popu_list[0][1].keys():
            method_arr = [popu_list[i][1][name] for i in range(len(popu_list))]
            method_arr = [(a, i) for i, a in enumerate(method_arr)]
            method_arr.sort()
            for rank, (_, idx) in enumerate(method_arr):
                geno2scores[popu_list[idx][0]] += np.log(rank + 1)
        return sorted(popu_list, key=lambda x: -geno2scores[x[0]])
    else:
        return sorted(popu_list, key=lambda x:-x[1]) # Sort by fitness in descending order (higher score is better)

def main():
    args = parse_arguments()
    if args.nm == 'TER':
        global CACHE_MAX_CAP
        CACHE_MAX_CAP *= 5

    timestamp = time.strftime("[%y.%m.%d_%H:%M:%S]", time.localtime())
    save_dir = f'Result/Evolution-Search/{args.ds}/{args.ss}/{args.nm}/{timestamp}'
    os.makedirs(save_dir, exist_ok=True)
    def log(txt):
        with open(os.path.join(save_dir, 'log.txt'), 'a') as file:
            print(txt, file=file)
            print(txt)

    log(args) # Namespace

    set_seed(args.seed)
    if args.nm not in LOADER_NMS:
        if args.nm not in DATA_INDEPENDENT_NMS:
            train_loader, _ = get_dataloaders(args.bs, args.bs, args.ds, args.num_data_workers)
            args.train_loader = train_loader
            get_list_start_time = time.time()
            train_loader_list = list(train_loader)
            args.train_loader_list = train_loader_list
            print(f">>> Got train loader list, its length is {len(train_loader_list)}, cost {parse_second_to_format(time.time() - get_list_start_time)} .")
            INPUTS = get_random_inputs(train_loader_list, args)
        else: # for data-independence
            if args.ds == 'ImageNet1k':
                INPUTS = torch.randn(args.bs, 3, 224, 224, device = args.device)
            else:
                INPUTS = torch.randn(args.bs, 3, 32, 32, device = args.device)
    else:
        train_loader, _ = get_dataloaders(args.bs, args.bs, args.ds, args.num_data_workers)
        args.train_loader = train_loader
        DATA_ARRAY = []
        for batchid, batch in enumerate(train_loader):
            if batchid == 2:
                break
            if isinstance(batch, dict):
                if isinstance(batch['label'], int):
                    batch['label'] = torch.tensor(batch['label'])
                datax, datay = batch['image'].cuda(), batch['label'].cuda()
            else:
                if isinstance(batch[1], int):
                    batch[1] = torch.tensor(batch[1])
                datax, datay = batch[0].cuda(), batch[1].cuda()
            DATA_ARRAY.append([datax, datay])
        INPUTS = DATA_ARRAY[0][0]
        args.DATA_ARRAY = DATA_ARRAY
    args.INPUTS = INPUTS

    ss = SearchSpace.SearchSpace(args=args)

    best_archs_path = os.path.join(save_dir, 'best_structure.txt')
    if os.path.isfile(best_archs_path):
        print('skip ' + best_archs_path)
        return None
    
    global CACHE_DICT
    cache_path = os.path.join(f'Result/Evolution-Search/{args.ds}/{args.ss}/{args.nm}', 'cache.pkl')
    if os.path.exists(cache_path):
        with open(cache_path, 'rb') as f:
            CACHE_DICT = pickle.load(f)
            log(f'>>> CACHE loaded, length of CACHE: {len(CACHE_DICT)}')
    
    popu_list = [ss.make_random_geno() for _ in range(args.num_popu)] # geno or (geno, zc_score, ground_truth)

    zc_score_matrix = []
    ground_truth_matrix = []
    total_start_time = time.time()
    popu_matrix = []
    try:
        for iter_count in range(args.evo_max_iter):
            iter_start_time = time.time()
            timestamp = time.strftime("[%y.%m.%d_%H:%M:%S]", time.localtime())
            _log = f'{timestamp} ===> Iteration: {iter_count}\n'

            # Batch evaluate all individuals
            _popu_list = evaluate_individuals(popu_list, ss, args)
            popu_list = get_sorted_popu_list(_popu_list) # Sort by fitness in descending order
            popu_list = popu_list[: int(len(popu_list) * args.elite_ratio)] # Screening elite individuals
            
            popu_matrix.append(popu_list)

            if isinstance(popu_list[0][1], dict): # Fitness is a non-linear aggragated score
                zc_score_list = [next(iter(popu[1].values())) for popu in popu_list]
            else:
                # zc_score_list = [popu[1][args.nm] for popu in popu_list]
                zc_score_list = [popu[1] for popu in popu_list]
            ground_truth_list = [popu[2] for popu in popu_list]

            key = f'{iter_count}-zc'
            zc_score_list = np.array(zc_score_list)
            zc_min = np.min(zc_score_list).item()
            zc_max = np.max(zc_score_list).item()
            zc_mean = np.mean(zc_score_list).item()
            zc_std = np.std(zc_score_list).item()
            VISUAL_DICT[key] = zc_min, zc_max, zc_mean, zc_std
            
            key = f'{iter_count}-gt'
            ground_truth_list = np.array(ground_truth_list)
            gt_min = np.min(ground_truth_list).item()
            gt_max = np.max(ground_truth_list).item()
            gt_mean = np.mean(ground_truth_list).item()
            gt_std = np.std(ground_truth_list).item()
            VISUAL_DICT[key] = gt_min, gt_max, gt_mean, gt_std

            zc_score_matrix.append(zc_score_list)
            ground_truth_matrix.append(ground_truth_list)

            _log += f'Length of cache: {len(CACHE_DICT)}\n'
            _log += f'ZC score({args.nm}) range: [{zc_min:.2e}, {zc_max:.2e}]\n'
            _log += f'ZC score({args.nm}) mean ± std: {zc_mean:.2e} ± {zc_std:.2e}\n'
            _log += f'Ground truth range: [{gt_min:.2f}%, {gt_max:.2f}%]\n'
            _log += f'Ground truth mean ± std: {gt_mean:.2f} ± {gt_std:.2f}%\n'
            total_end_time = time.time()
            _log += f'Iteration cost {parse_second_to_format(total_end_time - iter_start_time)}.\nCurrent cost {parse_second_to_format(total_end_time - total_start_time)}.\n'

            if iter_count == args.evo_max_iter - 1: # No crossover mutation is performed in the last generation
                break

            if args.es_mutat_mode == 'crossover_mutation':
                popu_list, convergence_sign = ss.crossover_mutation(popu_list)
            elif args.es_mutat_mode == 'mutation_only':
                popu_list, convergence_sign = ss.mutation(popu_list)
            else:
                raise ValueError(f'Unknown Evolution Search Mode: {args.es_mutat_mode}')
            torch.cuda.empty_cache()

            if convergence_sign:
                log('Convergence.')
                visualization(iter_count+1, save_dir, args, convergence_sign)
                break

            if (iter_count + 1) % args.log_freq == 0:
                timestamp = time.strftime("[%y.%m.%d_%H:%M:%S]", time.localtime())
                print(f'[GPU: {args.gpu}, Search Space: {args.ss}], ZC proxy: {args.nm}, NUM POPU: {args.num_popu}')
                log(_log)
                visualization(iter_count+1, save_dir, args, convergence_sign)

            if os.path.exists(cache_path):
                with open(cache_path, 'rb') as f:
                    CACHE_DICT.update(pickle.load(f))

            # Limit CACHE_DICT to a maximum of 32768 entries
            if len(CACHE_DICT) > CACHE_MAX_CAP:
                keys = random.sample(list(CACHE_DICT.keys()), CACHE_MAX_CAP)
                CACHE_DICT = {k: CACHE_DICT[k] for k in keys}

            with open(cache_path, 'wb') as file:
                pickle.dump(CACHE_DICT, file)
            pass
    
            popu_matrix_path = f'{save_dir}/popu_list_data.pkl'
            with open(popu_matrix_path, 'wb') as file:
                pickle.dump(popu_matrix, file)
            pass

    except KeyboardInterrupt:
        pass
        
    with open(best_archs_path, 'a') as file:
        for i, individual in enumerate(popu_list):
            if not isinstance(individual, tuple):
                continue
            (geno, zc_score, ground_truth) = individual
            arch = ss.query_arch_by_geno(geno)
            print(f'Index: {i+1}', file=file)
            print(f'Arch: {arch}', file=file)
            print(f'ZC score: {(next(iter(zc_score.values())) if isinstance(zc_score, dict) else zc_score):.2e}', file=file)
            print(f'Ground Truth: {ground_truth:.2f}%', file=file)
            print('', file=file)
        pass
    pass
        

if __name__ == '__main__':
    main()