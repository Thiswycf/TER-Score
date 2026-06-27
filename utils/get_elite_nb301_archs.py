
import os
import sys
import time
import torch
import random
import pickle
import argparse
import numpy as np
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from SearchSpace import SearchSpace
from concurrent.futures import ThreadPoolExecutor, as_completed
from multiprocessing import cpu_count

CACHE_DICT = {}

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
    parser.add_argument('--gpu', type=int, default=0, help='GPU index to work on')
    parser.add_argument('--N', type=int, default=2000, help='Total number of elite individuals')
    parser.add_argument('--lowest_acc', default=94.0, type=float, help='Lowest accuracy threshold for elite individuals')
    parser.add_argument('--num_popu', default=500, type=int, help='Population size')
    parser.add_argument('--elite_ratio', type=float, default=0.1, help='Elite population / random individuals account for num_popu proportion')
    parser.add_argument('--mutat', type=float, default=0.1, help='Chromosome mutation probability per segment')
    parser.add_argument('--min_params', type=float, default=None, help='min params allowed')
    parser.add_argument('--max_params', type=float, default=None, help='max params allowed')
    parser.add_argument('--seed', type=int, default=42, help='manual seed')
    parser.add_argument('--log_freq', type=int, default=1, help='log freqency')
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

def evaluate_single_individual(individual, ss):
    """Evaluate a function for a single individual"""
    if not isinstance(individual, tuple):
        geno = individual
        ground_truth = ss.get_ground_truth(geno)
        return (geno, ground_truth)
    else:
        return individual

def evaluate_individual(individual_list, ss):
    """Use thread pool to evaluate multiple individuals in parallel"""
    # Create a thread pool and use the number of threads in the CPU cores
    num_threads = min(cpu_count(), len(individual_list), 8)
    results = []
    
    with ThreadPoolExecutor(max_workers=num_threads) as executor:
        # Submit all assessment tasks
        future_to_individual = {
            executor.submit(evaluate_single_individual, individual, ss): individual 
            for individual in individual_list
        }
        
        # collect results
        for future in as_completed(future_to_individual):
            try:
                result = future.result()
                results.append(result)
            except Exception as e:
                print(f"An error occurred during the evaluation process: {e}")
                raise e
    
    return results

def main():
    args = parse_arguments()

    timestamp = time.strftime("[%y.%m.%d_%H:%M:%S]", time.localtime())
    save_path = f'Result/nb301/lowest_acc{args.lowest_acc:.2f}%_acc_genotypes-{args.N}.pkl'
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    def log(txt):
        with open(os.path.join(os.path.dirname(save_path), 'log.txt'), 'a') as file:
            print(txt, file=file)
            print(txt)

    log(args) # Namespace

    set_seed(args.seed)

    args.ss = 'nb301'
    args.ds = 'cifar10'
    ss = SearchSpace.SearchSpace(args=args)
    
    popu_list = [ss.make_random_geno() for _ in range(args.num_popu)] # geno or (geno, zc_score, ground_truth)

    total_start_time = time.time()
    result_pair = []
    geno_set = set()
    try:
        iter_count = 1
        while len(result_pair) < args.N:
            iter_start_time = time.time()
            timestamp = time.strftime("[%y.%m.%d_%H:%M:%S]", time.localtime())
            _log = f'{timestamp} ===> Iteration: {iter_count}\n'

            # Batch evaluate all individuals
            _popu_list = evaluate_individual(popu_list, ss)
            popu_list = sorted(_popu_list, key=lambda x:-x[1]) # Sort by fitness in descending order
            # 截取ground-truth大于lowest_acc的架构，加入result_archs
            elite_archs = [popu for popu in popu_list if popu[1] >= args.lowest_acc]
            for geno, acc in elite_archs:
                if geno not in geno_set and len(result_pair) < args.N:
                    result_pair.append((acc, geno))
                    geno_set.add(geno)
            
            # 从popu_list中删除已加入result_archs的架构
            popu_list = [popu for popu in popu_list if popu[1] < args.lowest_acc]
            
            # 最多保留int(len(原popu_list)*args.elite_ratio)个进入下一轮
            if len(popu_list) > int((len(elite_archs) + len(popu_list)) * args.elite_ratio):
                popu_list = popu_list[: int((len(elite_archs) + len(popu_list)) * args.elite_ratio)]
            
            acc_list = [popu[1] for popu in popu_list]
            if len(acc_list) > 0:
                acc_min, acc_max, acc_mean, acc_std = min(acc_list), max(acc_list), np.mean(acc_list), np.std(acc_list)
                _log += f'Length of result_archs: {len(result_pair)}, reach {100 * len(result_pair) / args.N:.2f}%\n'
                _log += f'Popu ground truth range: [{acc_min:.2f}%, {acc_max:.2f}%]\n'
                _log += f'Popu ground truth mean ± std: {acc_mean:.2f} ± {acc_std:.2f}%\n'
            else:
                _log += f'Popu ground truth range: [N/A%, N/A%]\n'
                _log += f'Popu ground truth mean ± std: [N/A%, N/A%]\n'
            
            if len(result_pair) > 0:
                acc_min, acc_max, acc_mean, acc_std = min(result_pair, key=lambda x: x[0])[0], max(result_pair, key=lambda x: x[0])[0], np.mean([x[0] for x in result_pair]), np.std([x[0] for x in result_pair])
                _log += f'Result ground truth range: [{acc_min:.2f}%, {acc_max:.2f}%]\n'
                _log += f'Result ground truth mean ± std: {acc_mean:.2f} ± {acc_std:.2f}%\n'
            else:
                _log += f'Result ground truth range: [N/A%, N/A%]\n'
                _log += f'Result ground truth mean ± std: [N/A%, N/A%]\n'
            total_end_time = time.time()
            _log += f'Iteration cost {parse_second_to_format(total_end_time - iter_start_time)}.\nCurrent cost {parse_second_to_format(total_end_time - total_start_time)}.\n'

            popu_list, convergence_sign = ss.crossover_mutation(popu_list)
            # popu_list, convergence_sign = ss.mutation(popu_list)
            torch.cuda.empty_cache()

            if convergence_sign:
                log('Convergence.')
                break

            if (iter_count + 1) % args.log_freq == 0:
                log(_log)

            iter_count += 1
            pass

    except KeyboardInterrupt:
        return

    result_pair = list(map(lambda x: str((x[0], ss.get_genotype(x[1]))), result_pair))
    with open(save_path, 'wb') as file:
        pickle.dump(result_pair, file)
    log('Save result_archs to ' + save_path)
        

if __name__ == '__main__':
    main()