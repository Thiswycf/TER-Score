import os
import pickle
import argparse
import numpy as np
from scipy import stats
from collections import *
from public import *
import pandas as pd

def parse_arguments():
    parser = argparse.ArgumentParser(description='Zero-cost Metrics for TranNAS-Bench-101')
    parser.add_argument('--ds', type=str, default='301')
    parser.add_argument('--transpose', action='store_true', default=False)
    parser.add_argument('--P', type=int, default=1000, help='Param P of nDCG@P')
    parser.add_argument('--bs', type=int, default=None, help='batch size')
    args = parser.parse_args()
    return args

DATASET2ROOT = {
    'nats': 'Result/NATS/',
    '201': 'Result/NATS/tss/',
    'tss': 'Result/NATS/tss/',
    'sss': 'Result/NATS/sss/',
    '301': 'Result/nb301/',
    'tnb101': 'Result/TNB101',
    'macro': 'Result/TNB101/macro',
    'micro': 'Result/TNB101/micro',
}

args = parse_arguments()
if args.ds is not None:
    ROOT = DATASET2ROOT[args.ds]
else:
    ROOT = 'Result/NATS/tss/'

sp_dict = defaultdict(dict)
kt_dict = defaultdict(dict)
nDCG_dict = defaultdict(dict)
error_dict = {}
nan_dict = defaultdict(list)

task2metric = {
    'class_scene': 'test_top1',
    'class_object': 'test_top1',
    'room_layout': 'test_neg_loss',
    'jigsaw': 'test_top1',
    'segmentsemantic': 'test_mIoU',
    'normal': 'test_ssim',
    'autoencoder': 'test_ssim',
}

dataset2name = {
    'class_scene':      'SCENE',
    'class_object':     'OBJECT',
    'room_layout':      'ROOM',
    'jigsaw':           'JIGSAW',
    'segmentsemantic':  'SEGMENT',
    'normal':           'NORMAL',
    'autoencoder':      'AUTOENC',
    'cifar100':         'C100',
    'cifar10':          'C10',
    'ImageNet16-120':   'IN16-120',
}

benchmark2name = {
    'nb301': 'NB301',
    'NATS': 'NATS',
    'TNB101': 'TNB101',
}

searchspace2name = {
    'tss': 'T',
    'sss': 'S',
    'micro': 'I',
    'macro': 'A',
}

def ndcg_score(acc_lst, metric_lst, P=1000):
    # 归一化acc_lst和metric_lst到[0, 1]区间
    def normalize(lst):
        return lst
        if len(lst) == 0:
            return lst
        min_val = min(lst)
        max_val = max(lst)
        if max_val == min_val:
            return [0] * len(lst)
        return [(x - min_val) / (max_val - min_val) for x in lst]

    def dcg_score(y_true, y_score, P):
        order = np.argsort(y_score)[::-1]
        y_true = np.take(y_true, order[:P])
        gains = 2 ** y_true - 1
        discounts = np.log2(np.arange(len(y_true)) + 2)
        return np.sum(gains / discounts)

    norm_acc_lst = np.array(normalize(acc_lst))
    norm_metric_lst = np.array(normalize(metric_lst))
    best = dcg_score(norm_acc_lst, norm_acc_lst, P)
    if best == 0:
        return 0
    return dcg_score(norm_acc_lst, norm_metric_lst, P) / best

def process_a_dict(zero_method_dict, root):
    global sp_dict, kt_dict, error_dict, nan_dict
    target_metric = 'valid-acc'
    benchmark, searchspace, dataset = None, None, None
    for bm, nm in benchmark2name.items():
        if bm in root:
            benchmark = nm
            break
    for ds, nm in dataset2name.items():
        if ds in root:
            dataset = nm
            break
    for task, metric in task2metric.items():
        if task in root:
            target_metric = metric
            break
    for ss, nm in searchspace2name.items():
        if ss in root:
            searchspace = nm
            break
    if target_metric not in zero_method_dict:
        return
    acc_lst = [a for _, a in zero_method_dict[target_metric]]

    # lowest_acc
    # lowest_acc = min(acc_lst)

    for zero_method, lst in zero_method_dict.items():
        if zero_method == target_metric:
            continue
        if isinstance(lst[0][1], dict):
            lsts = [(f'{zero_method}-{name}', [a[name] for _, a in lst]) for name in lst[0][1].keys()]
            # 如果单个代理返回的是字典，进行非线性聚合
            aggregated_scores = [0] * len(lsts[0][1]) # 初始化聚合得分列表
            for _, method_arr in lsts:
                method_arr = [(a, i) for i, a in enumerate(method_arr)]
                method_arr.sort()
                for rank, (_, idx) in enumerate(method_arr):
                    aggregated_scores[idx] += np.log(rank + 1)
            lsts.append((zero_method, aggregated_scores))
        else:
            lsts = [(zero_method, [a for _, a in lst])]
        for name, metric_lst in lsts:
            for zc, nm in zc2name.items():
                name = name.replace(zc, nm)
            sp = stats.spearmanr(metric_lst, acc_lst, nan_policy="omit")[0]
            kt = stats.kendalltau(metric_lst, acc_lst, nan_policy="omit")[0]
            nDCG = ndcg_score(acc_lst, metric_lst, P=args.P)
            _benchmark = f'{benchmark}-{searchspace}-{dataset}' if searchspace and dataset else benchmark
            if len(metric_lst) not in [15625, 32768, 10000, 4096, 3256, 2000, int(1e5)]:
                error_dict[(_benchmark, name)] = len(metric_lst)
                continue
            if _benchmark in sp_dict and name in sp_dict[_benchmark]:
                raise Exception(f'Conflict raised by [{name}][{_benchmark}]')
            sp_dict[_benchmark][name] = round(sp, 3)
            kt_dict[_benchmark][name] = round(kt, 3)
            nDCG_dict[_benchmark][name] = round(nDCG, 3)
            # sp_dict[f'{lowest_acc:.2f}%'][name] = round(sp, 3) # lowest acc
            # kt_dict[f'{lowest_acc:.2f}%'][name] = round(kt, 3) # lowest acc

            if name not in zc2publication:
                print(f'warning: {name} not in zc2publication dict')
            else:
                sp_dict['Publication'][name] = zc2publication[name]
                kt_dict['Publication'][name] = zc2publication[name]

            if np.isnan(sp) or np.isnan(kt):
                nan_dict[name].append(_benchmark)

for root, dirs, files in os.walk(ROOT):
    for file in files:
        if 'zero_method_dict' in file:
            log_path = os.path.join(root, 'log.txt')
            with open(log_path, 'r') as f:
                log_content = f.readline().strip()
                
                # if f'N={int(1e5)},' not in log_content:
                #     continue
                # if f'N={int(1e5)},' in log_content or 'lowest_acc=9' in log_content: # nb301 1e4
                #     continue
                if f'N={int(1e4)},' in log_content or 'lowest_acc=9' in log_content: # nb301 1e5
                    continue
                # if 'lowest_acc=94.3' not in log_content:
                #     continue

                if args.bs is not None and f'bs={args.bs}' not in log_content:
                    continue
            file_path = os.path.join(root, file)
            try:
                with open(file_path, 'rb') as f:
                    zero_method_dict = pickle.load(f)
            except Exception as e:
                print(f'Error loading {file_path}: {e}')
                continue
            process_a_dict(zero_method_dict, root)

for (key, name), length in error_dict.items():
    if key in sp_dict and name in sp_dict[key]:
        continue
    print(f'ERROR: {name} in {key} is {length}')
if len(nan_dict) > 0:
    print(f'NAN zc-proxy: {", ".join(nan_dict.keys())}')

# IS_TRANSPOSE = False
IS_TRANSPOSE = True
if args.ds == 'tnb101':
    IS_TRANSPOSE = not IS_TRANSPOSE
if args.transpose:
    IS_TRANSPOSE = not IS_TRANSPOSE

# ======================= 创建 sp.csv =======================
sp_df = pd.DataFrame.from_dict(sp_dict, orient='index')
sp_df = sp_df.transpose() # row -> col
# 分离 Publication 列
if 'Publication' in sp_df.columns:
    pub_col_sp = sp_df['Publication']
    sp_df = sp_df.drop(columns=['Publication'])
else:
    pub_col_sp = None

# 转换其他列为数值
sp_df = sp_df.apply(pd.to_numeric, errors='coerce')
sp_df = sp_df.transpose() # col -> row
# 排序列名（非 Publication）按均值升序
sorted_cols_sp = sp_df.mean().sort_values(ascending=True).index.tolist()
sp_df = sp_df[sorted_cols_sp]
sp_df = sp_df.transpose() # row -> col
# 恢复 Publication 列
if pub_col_sp is not None:
    sp_df['Publication'] = pub_col_sp
sp_df = sp_df.transpose() # col -> row
# 转置并保存
if IS_TRANSPOSE:
    sp_df = sp_df.transpose()
sp_df.to_csv(f'{ROOT}/sp.csv')


# ======================= 创建 kt.csv =======================
kt_df = pd.DataFrame.from_dict(kt_dict, orient='index')
kt_df = kt_df.transpose() # row -> col
# 分离 Publication 列
if 'Publication' in kt_df.columns:
    pub_col_kt = kt_df['Publication']
    kt_df = kt_df.drop(columns=['Publication'])
else:
    pub_col_kt = None

# 转换其他列为数值
kt_df = kt_df.apply(pd.to_numeric, errors='coerce')
kt_df = kt_df.transpose() # col -> row
# 排序列名（非 Publication）按均值升序
sorted_cols_kt = kt_df.mean().sort_values(ascending=True).index.tolist()
kt_df = kt_df[sorted_cols_kt]
kt_df = kt_df.transpose() # row -> col
# 恢复 Publication 列
if pub_col_kt is not None:
    kt_df['Publication'] = pub_col_kt
kt_df = kt_df.transpose() # col -> row
# 转置并保存
if IS_TRANSPOSE:
    kt_df = kt_df.transpose()
kt_df.to_csv(f'{ROOT}/kt.csv')


# ======================= 创建 nDCG.csv =======================
nDCG_df = pd.DataFrame.from_dict(nDCG_dict, orient='index')
nDCG_df = nDCG_df.transpose() # row -> col
# 分离 Publication 列
if 'Publication' in nDCG_df.columns:
    pub_col_nDCG = nDCG_df['Publication']
    nDCG_df = nDCG_df.drop(columns=['Publication'])
else:
    pub_col_nDCG = None

# 转换其他列为数值
nDCG_df = nDCG_df.apply(pd.to_numeric, errors='coerce')
nDCG_df = nDCG_df.transpose() # col -> row
# 排序列名（非 Publication）按均值升序
sorted_cols_nDCG = nDCG_df.mean().sort_values(ascending=True).index.tolist()
nDCG_df = nDCG_df[sorted_cols_nDCG]
nDCG_df = nDCG_df.transpose() # row -> col
# 恢复 Publication 列
if pub_col_nDCG is not None:
    nDCG_df['Publication'] = pub_col_nDCG
nDCG_df = nDCG_df.transpose() # col -> row
# 转置并保存
if IS_TRANSPOSE:
    nDCG_df = nDCG_df.transpose()
nDCG_df.to_csv(f'{ROOT}/nDCG.csv')
