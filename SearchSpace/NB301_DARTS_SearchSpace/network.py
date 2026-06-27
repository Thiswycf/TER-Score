import os


from .operations import *
import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import namedtuple

Genotype = namedtuple('Genotype', 'normal normal_concat reduce reduce_concat')

def drop_path(x, drop_prob):
  if drop_prob > 0.:
    x = nn.functional.dropout(x, p=drop_prob)

  return x

class Cell(nn.Module):

  def __init__(self, genotype, C_prev_prev, C_prev, C, reduction, reduction_prev):
    super(Cell, self).__init__()

    if reduction_prev:
      self.preprocess0 = FactorizedReduce(C_prev_prev, C)
    else:
      self.preprocess0 = ReLUConvBN(C_prev_prev, C, 1, 1, 0, 1, True)
    self.preprocess1 = ReLUConvBN(C_prev, C, 1, 1, 0, 1, True)
    
    if reduction:
        op_names, indices = zip(*genotype.reduce)
        concat = genotype.reduce_concat # 2,3,4,5
    else:
        op_names, indices = zip(*genotype.normal)
        concat = genotype.normal_concat # 2,3,4,5
    self._compile(C, op_names, indices, concat, reduction)

    self.edges = []
    self.namespace = {}

  def _compile(self, C, op_names, indices, concat, reduction):
    assert len(op_names) == len(indices)
    self._steps = len(op_names) // 2 # 4
    self._concat = concat # 2,3,4,5
    self.multiplier = len(concat) # 4
    self._ops = nn.ModuleList()

    for name, index in zip(op_names, indices):
        stride = 2 if reduction and index < 2 else 1
        op = OPS[name](C, C, stride, True)
        self._ops += [op]
    self._indices = indices
    
  def getTopo(self):
    return self.edges

  def topo_forward(self, s0, s1, drop_prob, source0, source1, index):
    def _process_name(name):
        self.namespace[name] = self.namespace.get(name, 0) + 1
        if self.namespace[name] > 1:
            name += f'({self.namespace[name]-1})'
        return name
    def _forward(module, s, source):
      # Input: module, data, source
      # Output: edge, processed data, source of processed data
      target = f'{index} th {module.__class__.__name__}'
      if module != self.preprocess0 and module != self.preprocess1:
        target += '_op'
      target = _process_name(target)
      res = module(s)
      return (source, target, s), res, target
    edge0, s0, source0 = _forward(self.preprocess0, s0, source0)
    edge1, s1, source1 = _forward(self.preprocess1, s1, source1)
    self.edges.append(edge0)
    self.edges.append(edge1)

    states = [(s0, source0), (s1, source1)]
    for i in range(self._steps):
      h1, sou1 = states[self._indices[2*i]]
      h2, sou2 = states[self._indices[2*i+1]]
      op1 = self._ops[2*i]
      op2 = self._ops[2*i+1]
      edge1, h1, sou1 = _forward(op1, h1, sou1)
      edge2, h2, sou2 = _forward(op2, h2, sou2)
      self.edges.append(edge1)
      self.edges.append(edge2)
      if self.training and drop_prob > 0.:
        if not isinstance(op1, Identity):
          h1 = drop_path(h1, drop_prob)
        if not isinstance(op2, Identity):
          h2 = drop_path(h2, drop_prob)
      target = _process_name(f'{index} th Residual Add')
      self.edges.append((sou1, target, h1))
      self.edges.append((sou2, target, h2))
      s = h1 + h2
      states += [(s, target)]
    for i in self._concat:
      data, sou = states[i]
      self.edges.append((sou, f'{index} th Cat', data))
    return torch.cat([states[i][0] for i in self._concat], dim=1), f'{index} th Cat'

  def topo_forward_with_op_obj(self, s0, s1, drop_prob, source0, source1, index):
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
    edge0, s0, source0 = _forward(self.preprocess0, s0, source0)
    edge1, s1, source1 = _forward(self.preprocess1, s1, source1)
    self.edges.append(edge0)
    self.edges.append(edge1)

    states = [(s0, source0), (s1, source1)]
    for i in range(self._steps):
      h1, sou1 = states[self._indices[2*i]]
      h2, sou2 = states[self._indices[2*i+1]]
      op1 = self._ops[2*i]
      op2 = self._ops[2*i+1]
      edge1, h1, sou1 = _forward(op1, h1, sou1)
      edge2, h2, sou2 = _forward(op2, h2, sou2)
      self.edges.append(edge1)
      self.edges.append(edge2)
      if self.training and drop_prob > 0.:
        if not isinstance(op1, Identity):
          h1 = drop_path(h1, drop_prob)
        if not isinstance(op2, Identity):
          h2 = drop_path(h2, drop_prob)
      target = (None, _process_name(f'{index} th Residual Add'))
      self.edges.append((sou1, target, h1))
      self.edges.append((sou2, target, h2))
      s = h1 + h2
      states += [(s, target)]
    target = (None, f'{index} th Cat')
    for i in self._concat:
      data, sou = states[i]
      self.edges.append((sou, target, data))
    return torch.cat([states[i][0] for i in self._concat], dim=1), target

  def forward(self, s0, s1, drop_prob): # org
    s0 = self.preprocess0(s0)
    s1 = self.preprocess1(s1)

    states = [s0, s1]
    for i in range(self._steps):
      h1 = states[self._indices[2*i]]
      h2 = states[self._indices[2*i+1]]
      op1 = self._ops[2*i]
      op2 = self._ops[2*i+1]
      h1 = op1(h1)
      h2 = op2(h2)
      if self.training and drop_prob > 0.:
        if not isinstance(op1, Identity):
          h1 = drop_path(h1, drop_prob)
        if not isinstance(op2, Identity):
          h2 = drop_path(h2, drop_prob)
      s = h1 + h2
      states += [s]
    return torch.cat([states[i] for i in self._concat], dim=1)

class Network(nn.Module):
    def __init__(self, C_init, num_classes, layers, genotype):
        self.drop_path_prob = 0.
        super(Network, self).__init__()
        
        self._layers = layers

        C_prev_prev, C_prev, C_curr = C_init, C_init, C_init

        self.cells = nn.ModuleList()
        reduction_prev = False

        for i in range(layers):
            if i in [layers // 3, 2 * layers // 3]:
                C_curr *= 2
                reduction = True
            else:
                reduction = False
            cell = Cell(genotype, C_prev_prev, C_prev, C_curr, reduction, reduction_prev)
            reduction_prev = reduction
            self.cells += [cell]

            C_prev_prev, C_prev = C_prev, cell.multiplier * C_curr

        self.global_pooling = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(C_prev, num_classes)

        self.edges = []

    def getTopo(self):
        for i, cell in enumerate(self.cells):
            _edges = cell.getTopo()
            self.edges.extend(_edges)
        return 'source', 'sink', self.edges

    def topo_forward(self, input):
        s0, source0 = input, 'source'
        s1, source1 = input, 'source'
        
        for i, cell in enumerate(self.cells):
            (s0, source0), (s1, source1) = (s1, source1), cell.topo_forward(s0, s1, self.drop_path_prob, source0, source1, i)
          
        self.edges.append((source1, 'sink', s1))

        out = self.global_pooling(s1)
        out = out.view(out.size(0), -1)
        logits = self.classifier(out)
        return out, logits
    
    def topo_forward_with_op_obj(self, input):
        s0, source0 = input, (None, 'source')
        s1, source1 = input, (None, 'source')
        
        for i, cell in enumerate(self.cells):
            (s0, source0), (s1, source1) = (s1, source1), cell.topo_forward_with_op_obj(s0, s1, self.drop_path_prob, source0, source1, i)
          
        self.edges.append((source1, (None, 'sink'), s1))

        out = self.global_pooling(s1)
        out = out.view(out.size(0), -1)
        logits = self.classifier(out)
        return out, logits

    def forward(self, input): # org
        s0 = s1 = input

        for i, cell in enumerate(self.cells):
            s0, s1 = s1, cell(s0, s1, self.drop_path_prob)

        out = self.global_pooling(s1)
        out = out.view(out.size(0), -1)
        logits = self.classifier(out)
        return out, logits

    def forward_pre_GAP(self, input):
        s0 = s1 = input
        
        for i, cell in enumerate(self.cells):
            s0, s1 = s1, cell(s0, s1, self.drop_path_prob)

        out = s1
        return out

    def extract_cell_features(self, input):
        s0 = s1 = input
        
        layer_features = []
        for i, cell in enumerate(self.cells):
            s0, s1 = s1, cell(s0, s1, self.drop_path_prob)
            if s1.requires_grad:
                s1.retain_grad()
            layer_features.append(s1)

        return layer_features

