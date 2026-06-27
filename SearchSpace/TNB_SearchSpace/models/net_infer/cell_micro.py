import sys
import torch
import torch.nn as nn
from torchsummary import summary

from pathlib import Path

lib_dir = (Path(__file__).parent / '..' / '..').resolve()
if str(lib_dir) not in sys.path:
    sys.path.insert(0, str(lib_dir))
from models.net_ops.cell_ops import ReLUConvBN, OPS


class MicroCell(nn.Module):
    expansion = 1

    def __init__(self, cell_code, C_in, C_out, stride, affine=True, track_running_stats=True):
        """
        initialize a cell
        Args:
            cell_code: ['', '1', '13', '302']
            C_in: in channel
            C_out: out channel
            stride: 1 or 2
        """
        super(MicroCell, self).__init__()
        assert cell_code != 'basic'
        assert stride == 1 or stride == 2, 'invalid stride {:}'.format(stride)

        self.node_num = len(cell_code)
        self.edges = nn.ModuleList()
        self.nodes = list(range(len(cell_code)))  # e.g. [0, 1, 2, 3]
        assert self.nodes == list(map(len, cell_code))
        self.from_nodes = [list(range(i)) for i in self.nodes]  # e.g. [[], [0], [0, 1], [0, 1, 2]]
        self.from_ops = [list(range(n * (n - 1) // 2, n * (n - 1) // 2 + n))
                         for n in range(self.node_num)]  # e.g. [[], [0], [1, 2], [3, 4, 5]]
        self.stride = stride

        for node in self.nodes:
            for op_idx, from_node in zip(cell_code[node], self.from_nodes[node]):
                if from_node == 0:
                    edge = OPS[op_idx](C_in, C_out, self.stride, affine, track_running_stats)
                else:
                    edge = OPS[op_idx](C_out, C_out, 1, affine, track_running_stats)
                self.edges.append(edge)

        self.cell_code = cell_code
        self.C_in = C_in
        self.C_out = C_out

        self.__edges = []
        self.namespace = {}
    
    def getTopo(self):
        return self.__edges

    def topo_forward(self, inputs, source, index):
        def _process_name(name):
            self.namespace[name] = self.namespace.get(name, 0) + 1
            if self.namespace[name] > 1:
                name += f'({self.namespace[name]-1})'
            return name
        def _forward(module, s, source):
            # Input: module, data, source
            # Output: edge, processed data, source of processed data
            target = f'{index} th {module.__class__.__name__}'
            target = _process_name(target)
            res = module(s)
            return (source, target, s), res, target
        datas_sources_list = [(inputs, source)]
        # compute the out features for each nodes
        for node_idx in self.nodes:
            if node_idx == 0:
                continue
            node_feature_list = []
            res_target = _process_name(f'{index} th Residual Add')
            for from_op, from_node in zip(self.from_ops[node_idx], self.from_nodes[node_idx]):
                fea, sou = datas_sources_list[from_node]
                edge, fea, sou = _forward(self.edges[from_op], fea, sou)
                self.__edges.append(edge)
                edge = sou, res_target, fea
                self.__edges.append(edge)
                node_feature_list.append(fea)
            node_feature = torch.stack(node_feature_list).sum(0)
            datas_sources_list.append((node_feature, res_target))
        return datas_sources_list[-1]

    def topo_forward_with_op_obj(self, inputs, source, index):
        def _process_name(name):
            self.namespace[name] = self.namespace.get(name, 0) + 1
            if self.namespace[name] > 1:
                name += f'({self.namespace[name]-1})'
            return name
        def _forward(module, s, source):
            # Input: module, data, source
            # Output: edge, processed data, source of processed data
            target = f'{index} th {module.__class__.__name__}'
            target = (module, _process_name(target))
            res = module(s)
            return (source, target, s), res, target
        datas_sources_list = [(inputs, source)]
        # compute the out features for each nodes
        for node_idx in self.nodes:
            if node_idx == 0:
                continue
            node_feature_list = []
            res_target = (None, _process_name(f'{index} th Residual Add'))
            for from_op, from_node in zip(self.from_ops[node_idx], self.from_nodes[node_idx]):
                fea, sou = datas_sources_list[from_node]
                edge, fea, sou = _forward(self.edges[from_op], fea, sou)
                self.__edges.append(edge)
                edge = sou, res_target, fea
                self.__edges.append(edge)
                node_feature_list.append(fea)
            node_feature = torch.stack(node_feature_list).sum(0)
            datas_sources_list.append((node_feature, res_target))
        return datas_sources_list[-1]

    def forward(self, inputs): # org
        node_features = [inputs]
        # compute the out features for each nodes
        for node_idx in self.nodes:
            if node_idx == 0:
                continue
            node_feature_list = [self.edges[from_op](node_features[from_node]) for from_op, from_node in
                                 zip(self.from_ops[node_idx], self.from_nodes[node_idx])]
            # for i, nf in enumerate(node_feature_list):
            #     print(node_idx, self.from_nodes[node_idx][i], self.cell_code[node_idx][i], nf.shape)
            node_feature = torch.stack(node_feature_list).sum(0)
            # print(f"node_idx {node_idx} output:{node_feature.shape}\n")
            node_features.append(node_feature)
        return node_features[-1]


class ResNetBasicblock(nn.Module):
    expansion = 1

    def __init__(self, cell_code, inplanes, planes, stride=1, affine=True, track_running_stats=True, activation='relu'):
        super(ResNetBasicblock, self).__init__()
        assert cell_code == 'basic'
        assert stride == 1 or stride == 2, 'invalid stride {:}'.format(stride)
        self.conv_a = ReLUConvBN(inplanes, planes, 3, stride, 1, 1, affine, track_running_stats, activation=activation)
        self.conv_b = ReLUConvBN(planes, planes, 3, 1, 1, 1, affine, track_running_stats, activation=activation)
        self.downsample = None

        self.in_dim = inplanes
        self.out_dim = planes
        self.stride = stride
        self.num_conv = 2

        if stride != 1 or inplanes != planes * self.expansion:
            self.downsample = nn.Sequential(
                nn.Conv2d(inplanes, planes * self.expansion, kernel_size=1, stride=stride, padding=0, bias=False),
                nn.BatchNorm2d(planes * self.expansion, affine, track_running_stats),
            )

        self.edges = []

    def getTopo(self):
        return self.edges

    def topo_forward(self, inputs, source, index):
        inner_head = f'{index} th ResNetBasicblock inner_head'
        self.edges.append((source, inner_head, inputs))

        feature = self.conv_a(inputs)
        feature = self.conv_b(feature)

        if self.downsample is not None:
            residual = self.downsample(inputs)
        else:
            residual = inputs

        inner_tail = f'{index} th ResNetBasicblock inner_tail'
        self.edges.append((inner_head, inner_tail, residual))
        self.edges.append((source, inner_tail, feature))
        
        return residual + feature, inner_tail

    def topo_forward_with_op_obj(self, inputs, source, index):
        inner_head = (None, f'{index} th ResNetBasicblock inner_head')
        self.edges.append((source, inner_head, inputs))

        feature = self.conv_a(inputs)
        feature = self.conv_b(feature)

        if self.downsample is not None:
            residual = self.downsample(inputs)
        else:
            residual = inputs

        inner_tail = (None, f'{index} th ResNetBasicblock inner_tail')
        self.edges.append((inner_head, inner_tail, residual))
        self.edges.append((source, inner_tail, feature))
        
        return residual + feature, inner_tail

    def forward(self, inputs): # org

        feature = self.conv_a(inputs)
        feature = self.conv_b(feature)

        if self.downsample is not None:
            residual = self.downsample(inputs)
        else:
            residual = inputs
        return residual + feature


if __name__ == '__main__':
    code = ['', '0', '00', '000']
    cell = MicroCell(code, 8, 16, 2).cuda()
    # print(cell)
    # cell(8, 16, 16)
