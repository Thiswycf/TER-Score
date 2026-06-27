import os
import torch
import random
from copy import deepcopy


class SearchSpace:
    Tolerance = 100
    geno_set = set()
    def __init__(self, args) -> None:
        if isinstance(args, dict):
            ss_name = args['ss']
        else:
            ss_name = args.ss
        self.args = args
        assert ss_name in ['tss', 'sss', 'nb301', 'tnb101-macro', 'tnb101-micro'], f'Unknown search space name: {ss_name}'
        if ss_name == 'tss':
            from nats_bench import create # type: ignore
            from xautodl.models import get_cell_based_tiny_net # type: ignore
            # {'name': 'infer.tiny', 'C': 16, 'N': 5, 'arch_str': '|nor_conv_1x1~0|+|none~0|none~1|+|none~0|none~1|skip_connect~2|', 'num_classes': 10}
            MAX_CAP = 15625
            OPS = ["none", "skip_connect", "nor_conv_1x1", "nor_conv_3x3", "avg_pool_3x3"]
            # api = create(f'/your_path/data/NATS-Bench/NATS-tss-v1_0-3ffb9-simple', 'tss', fast_mode=True, verbose=False)
            api = create(f'/home/usr_name/data/NATS-Bench/NATS-tss-v1_0-3ffb9-simple', 'tss', fast_mode=True, verbose=False)
            from nas_201_api import NASBench201API as NB201API
            # nas201_api = NB201API('/your_path/data/nasbench201/NAS-Bench-201-v1_0-e61699.pth', verbose=False)
            nb201_api = NB201API('/home/usr_name/data/nasbench201/NAS-Bench-201-v1_0-e61699.pth', verbose=False)
            def query_arch_by_geno(geno):
                '''
                    Input geno, output arch
                '''
                _genos = geno.split('-')
                _N = 3
                i = 0
                _archs = []
                for _num in range(1, _N + 1):
                    __archs = []
                    for _node in range(_num):
                        __archs.append(f'{OPS[int(_genos[i])]}~{_node}')
                        i += 1
                    __arch = '|' + '|'.join(__archs) + '|'
                    _archs.append(__arch)
                arch_str = '+'.join(_archs)
                return arch_str
            self.query_arch_by_geno = query_arch_by_geno # Input geno, output arch
            def make_random_geno():
                '''
                    Output random geno
                '''
                _N = 3
                _genos = []
                for _num in range(1, _N + 1):
                    __genos = []
                    for _ in range(_num):
                        _random_index = random.randint(0, len(OPS) - 1)
                        __genos.append(_random_index)
                    _genos.extend(__genos)
                geno = '-'.join(str(a) for a in _genos)
                self.geno_set.add(geno)
                return geno
            self.make_random_geno = make_random_geno # Output random geno
            def get_model(geno):
                '''
                    Input geno, output model
                '''
                arch_str = query_arch_by_geno(geno)
                index = api.query_index_by_arch(arch_str)
                assert index >= 0 and index < 15625, f'arch_str {arch_str} not in Search Space!'
                config = api.get_net_config(index, self.args.ds)
                model = get_cell_based_tiny_net(config)
                return model
            self.get_model = get_model # Input geno, output model
            def get_ground_truth(geno, _api='nb201') -> float:
                '''
                    Input geno, output the accuracy provided by the API after training
                '''
                if _api == 'nb201':
                    arch_str = query_arch_by_geno(geno)
                    index = api.query_index_by_arch(arch_str)
                    assert index > 0 and index < 15625, f'arch_str {arch_str} not in Search Space!'
                    info = nb201_api.get_more_info(index, self.args.ds, iepoch=None, hp='200', is_random=False)
                    test_acc = info['test-accuracy']
                    return test_acc
                elif _api == 'tss':
                    arch_str = query_arch_by_geno(geno)
                    index = api.query_index_by_arch(arch_str)
                    assert index > 0 and index < 15625, f'arch_str {arch_str} not in Search Space!'
                    acc, _, _, _ = api.simulate_train_eval(index, dataset=self.args.ds, hp='200')
                    return acc
                else:
                    raise ValueError(f'Unknown api: {_api}')
            self.get_ground_truth = get_ground_truth # Input geno, output the accuracy provided by the API after training
            def single_bit_mutation(geno, determinate=False) -> str:
                '''
                    Mutate at a random position based on mutation probability
                '''
                if random.random() <= args.mutat or determinate:
                    _genos = geno.split('-')
                    _random_index = random.randint(0, len(_genos) - 1)
                    _genos[_random_index] = str(random.randint(0, len(OPS) - 1))
                    geno = '-'.join(_genos)
                return geno
            self.single_bit_mutation = single_bit_mutation # Mutate at a random position based on mutation probability
            def crossover_mutation(popu_list):
                '''
                    Randomly select a crossover point
                    Mutate each bit randomly
                    return: popu_list, sign(convergence signal)
                '''
                org_popu_list = deepcopy(popu_list)
                children = []
                loop_cnt = 0
                
                def get_valid_crossover_points(parent1, parent2):
                    '''Get all valid crossover points'''
                    return list(range(1, len(parent1.split('-'))))
                
                while len(children) + len(popu_list) < self.args.num_popu:
                    assert len(popu_list) > 1, f'Length of population: {len(popu_list)}'
                    parent1 = random.randint(0, len(popu_list) - 1)
                    parent2 = random.randint(0, len(popu_list) - 1)
                    if parent1 == parent2:
                        continue
                        
                    parent1 = popu_list[parent1][0]
                    parent2 = popu_list[parent2][0]
                    assert isinstance(parent1, str) and isinstance(parent2, str), f'Unsupport type: {type(parent1)} and {type(parent2)}'
                    parents = {parent1, parent2}
                    
                    # Get valid crossover points
                    valid_points = get_valid_crossover_points(parent1, parent2)
                    if not valid_points:  # If no valid crossover points, skip this pair of parents
                        continue
                        
                    # Randomly select a point from valid crossover points
                    co_index = random.choice(valid_points)
                    
                    # Crossover cell
                    p1 = parent1.split('-')
                    p2 = parent2.split('-')
                    child1 = p1[:co_index] + p2[co_index:]
                    child2 = p2[:co_index] + p1[co_index:]
                    child1 = '-'.join(child1)
                    child2 = '-'.join(child2)
                    
                    # Mutation
                    child1 = self.single_bit_mutation(child1, determinate=False)
                    child2 = self.single_bit_mutation(child2, determinate=False)
                    
                    # Validate and add offspring
                    new_come = False
                    if child1 not in parents and child1 not in self.geno_set:
                        children.append(child1)
                        self.geno_set.add(child1)
                        new_come = True
                        if len(children) + len(popu_list) == self.args.num_popu:
                            break
                            
                    if child2 not in parents and child2 not in self.geno_set:
                        children.append(child2)
                        self.geno_set.add(child2)
                        new_come = True
                        
                    if not new_come:
                        loop_cnt += 1
                        if loop_cnt == self.Tolerance:
                            return org_popu_list, True
                    else:
                        loop_cnt = 0
                        
                return popu_list + children, False
            self.crossover_mutation = crossover_mutation # Input popu_list, output the crossover-mutated popu_list and convergence signal
            def mutation(popu_list):
                '''
                    Randomly select a point for mutation
                '''
                org_popu_list = deepcopy(popu_list)
                loop_cnt = 0
                children = []
                while len(children) + len(popu_list) < self.args.num_popu and len(self.geno_set) < MAX_CAP:
                    parent = random.choice(popu_list)[0]
                    child = self.single_bit_mutation(parent, determinate=True)
                    child = self.is_geno_valid(child)
                    if child and child != parent and child not in self.geno_set:
                        children.append(child)
                        self.geno_set.add(child)
                        loop_cnt = 0
                    else:
                        loop_cnt += 1
                        if loop_cnt == self.Tolerance:
                            return org_popu_list, True
                return popu_list + children, False
            self.mutation = mutation # Input popu_list, output the mutated popu_list and convergence signal

        elif ss_name == 'nb301':
            # nb301
            import xgboost as xgb
            xgb.set_config(verbosity=0)
            import warnings
            warnings.filterwarnings("ignore", category=FutureWarning)
            from SearchSpace.NB301_DARTS_SearchSpace.api import Genotype
            from SearchSpace.NB301_DARTS_SearchSpace.network import Network
            if isinstance(args, dict):
                pass
            elif args.ds == 'cifar10':
                from darts_master.cnn.model import NetworkCIFAR as Real_Network
                self.C = 36
                self.NUM_CLASSES = 10
                self.LAYERS = 20
                self.INPUT_SIZE = (1, 3, 32, 32)
            elif args.ds == 'cifar100':
                from darts_master.cnn.model import NetworkCIFAR as Real_Network
                self.C = 16
                self.NUM_CLASSES = 100
                self.LAYERS = 20
                self.INPUT_SIZE = (1, 3, 32, 32)
            else:
                from darts_master.cnn.model import NetworkImageNet as Real_Network
                self.C = 48
                self.NUM_CLASSES = 100
                self.LAYERS = 14
                self.INPUT_SIZE = (1, 3, 224, 224)
            # genotype_config = Genotype(
            #     normal=[('sep_conv_3x3', 0), ('sep_conv_3x3', 1), ('sep_conv_3x3', 0), ('sep_conv_3x3', 1), ('sep_conv_3x3', 1), ('skip_connect', 0), ('skip_connect', 0), ('dil_conv_3x3', 2)],
            #     normal_concat=[2, 3, 4, 5],
            #     reduce=[('max_pool_3x3', 0), ('max_pool_3x3', 1), ('skip_connect', 2), ('max_pool_3x3', 1), ('max_pool_3x3', 0), ('skip_connect', 2), ('skip_connect', 2), ('max_pool_3x3', 0)],
            #     reduce_concat=[2, 3, 4, 5]
            # )
            OPS = ['sep_conv_3x3', 'sep_conv_5x5', 'dil_conv_3x3', 'dil_conv_5x5', 'max_pool_3x3', 'avg_pool_3x3', 'skip_connect']
            def query_arch_by_geno(geno: str):
                '''
                    Input geno, output arch
                '''
                geno_normal, geno_reduce = geno.split('+')
                geno_normal = geno_normal.split('-')
                geno_reduce = geno_reduce.split('-')

                i = 0
                normal, reduce = [], []
                for k in range(2, 6): # 2, 3, 4, 5
                    normal_op_index1, normal_in_node1, normal_op_index2, normal_in_node2 = geno_normal[i].split(',')
                    reduce_op_index1, reduce_in_node1, reduce_op_index2, reduce_in_node2 = geno_reduce[i].split(',')
                    i += 1

                    normal_op1, normal_op2 = OPS[int(normal_op_index1)], OPS[int(normal_op_index2)]
                    reduce_op1, reduce_op2 = OPS[int(reduce_op_index1)], OPS[int(reduce_op_index2)]
                    normal.extend([(normal_op1, int(normal_in_node1)), (normal_op2, int(normal_in_node2))])
                    reduce.extend([(reduce_op1, int(reduce_in_node1)), (reduce_op2, int(reduce_in_node2))])

                return f'normal = {normal}, reduce = {reduce}'
            self.query_arch_by_geno = query_arch_by_geno # Input geno, output arch
            self.success_random_geno = 0
            def make_random_geno():
                '''
                    Output random geno
                '''
                cnt = 0
                while True:
                    normal, reduce = [], []
                    for k in range(2, 6): # 2, 3, 4, 5
                        normal_op_index1 = random.randint(0, 6) # [0, 7)
                        normal_op_index2 = random.randint(0, 6)
                        normal_in_node1, normal_in_node2 = random.sample(range(0, k), 2)
                        if normal_in_node1 > normal_in_node2:
                            normal_in_node1, normal_in_node2 = normal_in_node2, normal_in_node1

                        normal.append(f'{normal_op_index1},{normal_in_node1},{normal_op_index2},{normal_in_node2}') # The third level is separated by commas

                        reduce_op_index1 = random.randint(0, 6)
                        reduce_op_index2 = random.randint(0, 6)
                        reduce_in_node1, reduce_in_node2 = random.sample(range(0, k), 2)
                        if reduce_in_node1 > reduce_in_node2:
                            reduce_in_node1, reduce_in_node2 = reduce_in_node2, reduce_in_node1

                        reduce.append(f'{reduce_op_index1},{reduce_in_node1},{reduce_op_index2},{reduce_in_node2}')
                    pass

                    geno_normal = '-'.join(normal) # The second level is separated by -
                    geno_reduce = '-'.join(reduce)
                    geno = f'{geno_normal}+{geno_reduce}' # The first level is separated by +

                    if (self.args.min_params is None and self.args.max_params is None) or self.check_params(geno):
                        self.success_random_geno += 1
                        break
                    cnt += 1
                    if cnt % 100 == 0:
                        import time
                        timestamp = time.strftime("%y.%m.%d_%H:%M:%S", time.localtime())
                        model = Real_Network(self.C, self.NUM_CLASSES, self.LAYERS, True, get_genotype(geno))
                        from ZeroShotProxy.compute_params_score import compute_nas_score as get_params
                        params = get_params(model, torch.randn(self.INPUT_SIZE))
                        print(f'[{timestamp}] Trying count: {cnt}, Success count: {self.success_random_geno}, params: {params}')

                return geno
            self.make_random_geno = make_random_geno # Output random geno
            def get_genotype(geno):
                '''
                    Input geno, output nb301.Genotype object
                '''
                geno_normal, geno_reduce = geno.split('+')
                geno_normal = geno_normal.split('-')
                geno_reduce = geno_reduce.split('-')

                i = 0
                normal, reduce = [], []
                for k in range(2, 6): # 2, 3, 4, 5
                    normal_op_index1, normal_in_node1, normal_op_index2, normal_in_node2 = geno_normal[i].split(',')
                    reduce_op_index1, reduce_in_node1, reduce_op_index2, reduce_in_node2 = geno_reduce[i].split(',')
                    i += 1

                    normal_op1, normal_op2 = OPS[int(normal_op_index1)], OPS[int(normal_op_index2)]
                    reduce_op1, reduce_op2 = OPS[int(reduce_op_index1)], OPS[int(reduce_op_index2)]
                    normal.extend([(normal_op1, int(normal_in_node1)), (normal_op2, int(normal_in_node2))])
                    reduce.extend([(reduce_op1, int(reduce_in_node1)), (reduce_op2, int(reduce_in_node2))])

                genotype = Genotype(normal=normal, normal_concat=[2, 3, 4, 5], reduce=reduce, reduce_concat=[2, 3, 4, 5])
                return genotype
            self.get_genotype = get_genotype # Input geno, output nb301.Genotype object
            def get_model(geno):
                '''
                    Input geno, output model
                '''
                genotype = self.get_genotype(geno)
                if self.args.ds == 'cifar10':
                    return Network(C_init=3, num_classes=10, layers=8, genotype=genotype)
                elif self.args.ds == 'cifar100':
                    return Network(C_init=3, num_classes=100, layers=8, genotype=genotype)
                elif self.args.ds == 'ImageNet1k':
                    return Network(C_init=3, num_classes=1000, layers=5, genotype=genotype)
            self.get_model = get_model # Input geno, output model
            def load_performance_model():
                # models_dir = '/your_path/data/nasbench301/nb_models'
                models_dir = '/home/usr_name/data/nasbench301/nb_models'
                model_paths = {
                    model_name : os.path.join(models_dir, '{}_v1.0'.format(model_name))
                    for model_name in ['xgb', 'gnn_gin', 'lgb_runtime']
                }
                ensemble_dir_performance = model_paths['xgb']
                print(f'>>> Loading performance model from {ensemble_dir_performance}')
                from time import time
                start_time = time()
                import nasbench301 as nb
                performance_model = nb.load_ensemble(ensemble_dir_performance)
                print(f'>>> Done, cost {time() - start_time:.2f} s')
                # 22.65s
                return performance_model
            self.performance_model = load_performance_model()
            def get_ground_truth(geno) -> float:
                '''
                    Input geno, output the accuracy provided by the API after training
                '''
                try:
                    genotype = self.get_genotype(geno)
                    acc = self.performance_model.predict(config=genotype, representation="genotype", with_noise=True)
                except Exception as e:
                    print(geno)
                    raise e
                return acc
            self.get_ground_truth = get_ground_truth # Input geno, output the accuracy provided by the API after training
            def single_bit_mutation(geno, determinate=False) -> str:
                '''
                    Mutate at a random position based on mutation probability
                '''
                if random.random() <= args.mutat or determinate:
                    # Parse genotype string
                    geno_normal, geno_reduce = geno.split('+')
                    geno_normal = geno_normal.split('-')
                    geno_reduce = geno_reduce.split('-')
                    
                    # Randomly select mutation position
                    mutation_type = random.choice(['normal', 'reduce'])
                    mutation_pos = random.randint(0, len(geno_normal)-1)
                    
                    if mutation_type == 'normal':
                        # Mutate normal cell
                        normal_op_index1, normal_in_node1, normal_op_index2, normal_in_node2 = geno_normal[mutation_pos].split(',')
                        mutation_field = random.choice(['op1', 'in1', 'op2', 'in2'])
                        
                        if mutation_field == 'op1':
                            normal_op_index1 = str(random.randint(0, 6))
                        elif mutation_field == 'in1':
                            # Optimization: directly generate non-repeating nodes
                            available_nodes = [str(i) for i in range(mutation_pos+2) if str(i) != normal_in_node2]
                            normal_in_node1 = random.choice(available_nodes)
                        elif mutation_field == 'op2':
                            normal_op_index2 = str(random.randint(0, 6))
                        else: # in2
                            # Optimization: directly generate non-repeating nodes
                            available_nodes = [str(i) for i in range(mutation_pos+2) if str(i) != normal_in_node1]
                            normal_in_node2 = random.choice(available_nodes)

                        # Ensure correct node order
                        if int(normal_in_node1) > int(normal_in_node2):
                            normal_in_node1, normal_in_node2 = normal_in_node2, normal_in_node1
                            normal_op_index1, normal_op_index2 = normal_op_index2, normal_op_index1
                            
                        geno_normal[mutation_pos] = f'{normal_op_index1},{normal_in_node1},{normal_op_index2},{normal_in_node2}'
                    else:
                        # Mutate reduce cell
                        reduce_op_index1, reduce_in_node1, reduce_op_index2, reduce_in_node2 = geno_reduce[mutation_pos].split(',')
                        mutation_field = random.choice(['op1', 'in1', 'op2', 'in2'])
                        
                        if mutation_field == 'op1':
                            reduce_op_index1 = str(random.randint(0, 6))
                        elif mutation_field == 'in1':
                            # Optimization: directly generate non-repeating nodes
                            available_nodes = [str(i) for i in range(mutation_pos+2) if str(i) != reduce_in_node2]
                            reduce_in_node1 = random.choice(available_nodes)
                        elif mutation_field == 'op2':
                            reduce_op_index2 = str(random.randint(0, 6))
                        else: # in2
                            # Optimization: directly generate non-repeating nodes
                            available_nodes = [str(i) for i in range(mutation_pos+2) if str(i) != reduce_in_node1]
                            reduce_in_node2 = random.choice(available_nodes)

                        # Ensure correct node order
                        if int(reduce_in_node1) > int(reduce_in_node2):
                            reduce_in_node1, reduce_in_node2 = reduce_in_node2, reduce_in_node1
                            reduce_op_index1, reduce_op_index2 = reduce_op_index2, reduce_op_index1
                            
                        geno_reduce[mutation_pos] = f'{reduce_op_index1},{reduce_in_node1},{reduce_op_index2},{reduce_in_node2}'
                    
                    # Recombine genotype string
                    geno_normal = '-'.join(geno_normal)
                    geno_reduce = '-'.join(geno_reduce)
                    return f'{geno_normal}+{geno_reduce}'
                return geno
            self.single_bit_mutation = single_bit_mutation # Mutate at a random position based on mutation probability
            def is_geno_valid(geno):
                '''
                    Check if geno is valid, avoid illegal situations of crossover mutation (connecting to the same point), and correct the reverse order of connected nodes (need to reverse the nodes and their operations)
                    return: False if not valid else geno
                '''
                geno_normal, geno_reduce = geno.split('+')
                geno_normal = geno_normal.split('-')
                geno_reduce = geno_reduce.split('-')

                i = 0
                new_geno_normal, new_geno_reduce = [], []
                for k in range(2, 6): # 2, 3, 4, 5
                    normal_op_index1, normal_in_node1, normal_op_index2, normal_in_node2 = geno_normal[i].split(',')
                    reduce_op_index1, reduce_in_node1, reduce_op_index2, reduce_in_node2 = geno_reduce[i].split(',')
                    i += 1

                    if normal_in_node1 == normal_in_node2 or reduce_in_node1 == reduce_in_node2: # Avoid illegal situations of crossover mutation (connecting to the same point)
                        return False
                    
                    if normal_in_node1 > normal_in_node2: # Correct the reverse order of connected nodes
                        normal_in_node1, normal_in_node2 = normal_in_node2, normal_in_node1
                        # Reverse the nodes and their operations
                        normal_op_index1, normal_op_index2 = normal_op_index2, normal_op_index1

                    if reduce_in_node1 > reduce_in_node2:
                        reduce_in_node1, reduce_in_node2 = reduce_in_node2, reduce_in_node1
                        reduce_op_index1, reduce_op_index2 = reduce_op_index2, reduce_op_index1

                    new_geno_normal.append(f'{normal_op_index1},{normal_in_node1},{normal_op_index2},{normal_in_node2}')
                    new_geno_reduce.append(f'{reduce_op_index1},{reduce_in_node1},{reduce_op_index2},{reduce_in_node2}')

                new_geno_normal = '-'.join(new_geno_normal)
                new_geno_reduce = '-'.join(new_geno_reduce)
                new_geno = f'{new_geno_normal}+{new_geno_reduce}'
                return new_geno
            self.is_geno_valid = is_geno_valid # Check if geno is valid, avoid illegal situations of crossover mutation, and correct the reverse order of connected nodes (need to reverse the nodes and their operations)
            def check_params(child_geno):
                if self.args.min_params is None and self.args.max_params is None:
                    return True
                min_params = self.args.min_params if self.args.min_params is not None else 0
                max_params = self.args.max_params if self.args.max_params is not None else float('inf')
                if min_params > max_params:
                    raise ValueError(f'Min params {min_params} cannot be greater than max params {max_params}')
                model = Real_Network(self.C, self.NUM_CLASSES, self.LAYERS, False, get_genotype(child_geno))
                from ZeroShotProxy.compute_params_score import compute_nas_score as get_params
                params = get_params(model, torch.randn(self.INPUT_SIZE))
                return min_params <= params <= max_params
            self.check_params = check_params # Input child geno, output whether it meets the parameter quantity condition
            def crossover_mutation(popu_list):
                '''
                    Crossover mutation
                    Randomly select a crossover point
                    Mutate each bit randomly
                    return: popu_list, sign(convergence signal)
                '''
                org_popu_list = deepcopy(popu_list)
                children = []
                loop_cnt = 0
                
                def get_valid_crossover_points(parent1, parent2):
                    '''Get all valid crossover points'''
                    valid_points = []
                    parent1_normal, parent1_reduce = parent1.split('+')
                    parent2_normal, parent2_reduce = parent2.split('+')
                    
                    # Check crossover points for normal cell and reduce cell
                    for i in range(1, len(parent1_normal.split('-'))):
                        # Check if the crossed normal cell is valid
                        p1_normal = parent1_normal.split('-')[:i] + parent2_normal.split('-')[i:]
                        p2_normal = parent2_normal.split('-')[:i] + parent1_normal.split('-')[i:]
                        
                        # Check if the crossed reduce cell is valid
                        p1_reduce = parent1_reduce.split('-')[:i] + parent2_reduce.split('-')[i:]
                        p2_reduce = parent2_reduce.split('-')[:i] + parent1_reduce.split('-')[i:]
                        
                        # Check if the input nodes of each cell are valid
                        is_valid = True
                        # Check normal cell
                        for cell in p1_normal + p2_normal:
                            op1, in1, op2, in2 = map(int, cell.split(','))
                            if in1 == in2 or in1 > in2:  # Check self-loop and reverse order
                                is_valid = False
                                break
                        if not is_valid:
                            continue
                            
                        # Check reduce cell
                        for cell in p1_reduce + p2_reduce:
                            op1, in1, op2, in2 = map(int, cell.split(','))
                            if in1 == in2 or in1 > in2:  # Check self-loop and reverse order
                                is_valid = False
                                break
                        if is_valid:
                            valid_points.append(i)
                            
                    return valid_points
                
                while len(children) + len(popu_list) < self.args.num_popu:
                    assert len(popu_list) > 1, f'Length of population: {len(popu_list)}'
                    parent1 = random.randint(0, len(popu_list) - 1)
                    parent2 = random.randint(0, len(popu_list) - 1)
                    if parent1 == parent2:
                        continue
                        
                    parent1 = popu_list[parent1][0]
                    parent2 = popu_list[parent2][0]
                    assert isinstance(parent1, str) and isinstance(parent2, str), f'Unsupport type: {type(parent1)} and {type(parent2)}'
                    parents = {parent1, parent2}
                    
                    # Get legal intersection points
                    valid_points = get_valid_crossover_points(parent1, parent2)
                    if not valid_points:  # If there is no legal intersection, skip the parent pair
                        continue
                        
                    # Randomly select one of the legal intersections
                    co_index = random.choice(valid_points)
                    
                    # Crossover
                    parent1_normal, parent1_reduce = parent1.split('+')
                    parent2_normal, parent2_reduce = parent2.split('+')
                    
                    # Crossover normal cell
                    p1_normal = parent1_normal.split('-')
                    p2_normal = parent2_normal.split('-')
                    child1_normal = p1_normal[:co_index] + p2_normal[co_index:]
                    child2_normal = p2_normal[:co_index] + p1_normal[co_index:]
                    
                    # Crossover reduce cell
                    p1_reduce = parent1_reduce.split('-')
                    p2_reduce = parent2_reduce.split('-')
                    child1_reduce = p1_reduce[:co_index] + p2_reduce[co_index:]
                    child2_reduce = p2_reduce[:co_index] + p1_reduce[co_index:]
                    
                    # Combine offspring
                    child1 = '-'.join(child1_normal) + '+' + '-'.join(child1_reduce)
                    child2 = '-'.join(child2_normal) + '+' + '-'.join(child2_reduce)
                    
                    # Mutation
                    child1 = self.single_bit_mutation(child1, determinate=False)
                    child2 = self.single_bit_mutation(child2, determinate=False)
                    
                    # Verify and add children
                    new_come = False
                    if child1 not in parents and child1 not in self.geno_set and check_params(child1):
                        children.append(child1)
                        self.geno_set.add(child1)
                        new_come = True
                        if len(children) + len(popu_list) == self.args.num_popu:
                            break
                            
                    if child2 not in parents and child2 not in self.geno_set and check_params(child2):
                        children.append(child2)
                        self.geno_set.add(child2)
                        new_come = True
                        
                    if not new_come:
                        loop_cnt += 1
                        if loop_cnt == self.Tolerance:
                            return org_popu_list, True
                    else:
                        loop_cnt = 0
                        
                return popu_list + children, False
            self.crossover_mutation = crossover_mutation # Input popu_list, output the crossover-mutated popu_list and convergence signal
            def mutation(popu_list):
                '''
                    Single point mutation
                    Randomly select a point for mutation
                '''
                org_popu_list = deepcopy(popu_list)
                loop_cnt = 0
                children = []
                while len(children) + len(popu_list) < self.args.num_popu:
                    parent = random.choice(popu_list)[0]
                    child = self.single_bit_mutation(parent, determinate=True)
                    child = self.is_geno_valid(child)
                    if child and child != parent and child not in self.geno_set:
                        children.append(child)
                        self.geno_set.add(child)
                        loop_cnt = 0
                    else:
                        loop_cnt += 1
                        if loop_cnt == self.Tolerance:
                            return org_popu_list, True
                return popu_list + children, False
            self.mutation = mutation # Input popu_list, output the mutated popu_list and convergence signal



