import os
import time
import random
import pickle
from tqdm import tqdm
import xgboost as xgb
xgb.set_config(verbosity=0)
from collections import namedtuple

import nasbench301 as nb

Genotype = namedtuple('Genotype', 'normal normal_concat reduce reduce_concat')

class API():

    OPS = ['sep_conv_3x3', 'sep_conv_5x5', 'dil_conv_3x3', 'dil_conv_5x5', 'max_pool_3x3', 'avg_pool_3x3', 'skip_connect']

    def __init__(self, N=10000, result_root='Result/nb301', mode='performance', lowest_acc=94.0):
        version = '1.0'

        # current_dir = '/your_path/data/nasbench301'
        current_dir = '/home/usr_name/data/nasbench301'
        models_0_9_dir = os.path.join(current_dir, 'nb_models')
        model_paths_0_9 = {
            model_name : os.path.join(models_0_9_dir, '{}_v0.9'.format(model_name))
            for model_name in ['xgb', 'gnn_gin', 'lgb_runtime']
        }
        models_1_0_dir = os.path.join(current_dir, 'nb_models')
        model_paths_1_0 = {
            model_name : os.path.join(models_1_0_dir, '{}_v1.0'.format(model_name))
            for model_name in ['xgb', 'gnn_gin', 'lgb_runtime']
        }
        model_paths = model_paths_0_9 if version == '0.9' else model_paths_1_0

        if mode == 'performance':
            ensemble_dir_performance = model_paths['xgb']
            acc_genotypes_path = f'{result_root}/{f"lowest_acc{lowest_acc:.2f}%_" if lowest_acc > 0 else ""}acc_genotypes-{N}.pkl'
            if not os.path.exists(acc_genotypes_path):
                print(f'>>> Loading performance model...')
                start_time = time.time()
                print(ensemble_dir_performance)
                performance_model = nb.load_ensemble(ensemble_dir_performance)
                print(f'>>> Done, cost {time.time() - start_time:.2f} s')
                # 22.65s
                print(f'[{time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())}] Generate random genotypes & predict accuracy...')
                start_time = time.time()
                self.acc_genotypes = []
                # for _ in tqdm(range(0, N), ncols=75):
                #     gt = self.__get_random_genotype()
                #     acc = performance_model.predict(config=gt, representation="genotype", with_noise=True)
                #     self.acc_genotypes.append(str((acc, gt)))
                while len(self.acc_genotypes) < N:
                    geno = self.__get_random_genotype()
                    acc = performance_model.predict(config=geno, representation="genotype", with_noise=True)
                    if acc >= lowest_acc:
                        self.acc_genotypes.append(str((acc, geno)))
                        if len(self.acc_genotypes) % (N // 10) == 0:
                            print(f'[{time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())}] Generated {len(self.acc_genotypes)} genotypes')
                print(f'>>> Done, cost {time.time() - start_time:.2f} s')
                os.makedirs(os.path.dirname(acc_genotypes_path), exist_ok=True)
                with open(acc_genotypes_path, 'wb') as f:
                    pickle.dump(self.acc_genotypes, f)
                print(f'>>> Save {acc_genotypes_path}')

            with open(acc_genotypes_path, 'rb') as f:
                self.acc_genotypes = pickle.load(f)
            for i in range(len(self.acc_genotypes)):
                self.acc_genotypes[i] = eval(self.acc_genotypes[i])
            print(f'>>> Read {acc_genotypes_path}')

            random.shuffle(self.acc_genotypes)
        elif mode == 'runtime':
            ensemble_dir_runtime = model_paths['lgb_runtime']
            rt_genotypes_path = f'{result_root}/rt_genotypes-{N}.pkl'
            if not os.path.exists(rt_genotypes_path):
                print(f'>>> Loading runtime model...')
                start_time = time.time()
                print(ensemble_dir_runtime)
                runtime_model = nb.load_ensemble(ensemble_dir_runtime)
                print(f'>>> Done, cost {time.time() - start_time:.2f} s')
                # 22.65s
                print('>>> Generate random genotypes & predict runtime...')
                start_time = time.time()
                self.rt_genotypes = []
                for _ in tqdm(range(0, N), ncols=75):
                    geno = self.__get_random_genotype()
                    rt = runtime_model.predict(config=geno, representation="genotype", with_noise=True)
                    self.rt_genotypes.append(str((rt, geno)))
                print(f'>>> Done, cost {time.time() - start_time:.2f} s')
                os.makedirs(os.path.dirname(rt_genotypes_path), exist_ok=True)
                with open(rt_genotypes_path, 'wb') as f:
                    pickle.dump(self.rt_genotypes, f)
                print(f'>>> Save {rt_genotypes_path}')

            with open(rt_genotypes_path, 'rb') as f:
                self.rt_genotypes = pickle.load(f)
            for i in range(len(self.rt_genotypes)):
                self.rt_genotypes[i] = eval(self.rt_genotypes[i])
            print(f'>>> Read {rt_genotypes_path}')

            random.shuffle(self.rt_genotypes)
        else:
            raise ValueError(f'Invalid mode: {mode}')

        # exit(0) # exit if not os.path.exists(xxx_genotypes_path)

    def __get_random_genotype(self):
        normal, reduce = [], []
        for k in range(2, 6): # 2, 3, 4, 5
            normal_op1 = self.OPS[random.randint(0, 6)] # [0, 7)
            normal_op2 = self.OPS[random.randint(0, 6)]
            normal_in_node1, normal_in_node2 = random.sample(range(0, k), 2)
            if normal_in_node1 > normal_in_node2:
                normal_in_node1, normal_in_node2 = normal_in_node2, normal_in_node1

            normal.extend([(normal_op1, normal_in_node1), (normal_op2, normal_in_node2)])
            
            reduce_op1 = self.OPS[random.randint(0, 6)]
            reduce_op2 = self.OPS[random.randint(0, 6)]
            reduce_in_node1, reduce_in_node2 = random.sample(range(0, k), 2)
            if reduce_in_node1 > reduce_in_node2:
                reduce_in_node1, reduce_in_node2 = reduce_in_node2, reduce_in_node1

            reduce.extend([(reduce_op1, reduce_in_node1), (reduce_op2, reduce_in_node2)])

        genotype = Genotype(normal=normal, normal_concat=[2, 3, 4, 5], reduce=reduce, reduce_concat=[2, 3, 4, 5])
        
        return genotype