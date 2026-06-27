
import os
import sys
import genotypes
from graphviz import Digraph


def plot(genotype, filename):
  g = Digraph(
      format='pdf',
      edge_attr=dict(fontsize='20', fontname="times"),
      node_attr=dict(style='filled', shape='rect', align='center', fontsize='20', height='0.5', width='0.5', penwidth='2', fontname="times"),
      engine='dot'
  )
  g.body.extend(['rankdir=LR'])

  g.node("c_{k-2}", fillcolor='darkseagreen2')
  g.node("c_{k-1}", fillcolor='darkseagreen2')
  assert len(genotype) % 2 == 0
  steps = len(genotype) // 2

  for i in range(steps):
    g.node(str(i), fillcolor='lightblue')

  for i in range(steps):
    for k in [2*i, 2*i + 1]:
      op, j = genotype[k]
      if j == 0:
        u = "c_{k-2}"
      elif j == 1:
        u = "c_{k-1}"
      else:
        u = str(j-2)
      v = str(i)
      g.edge(u, v, label=op, fillcolor="gray")

  g.node("c_{k}", fillcolor='palegoldenrod')
  for i in range(steps):
    g.edge(str(i), "c_{k}", fillcolor="gray")

  # g.render(filename, view=True)
  g.render(filename)


if __name__ == '__main__':
  archs = "normal=[('sep_conv_5x5',0),('skip_connect',1),('sep_conv_5x5',0),('sep_conv_5x5',1),('sep_conv_3x3',0),('sep_conv_3x3',1),('skip_connect',0),('sep_conv_3x3',1)],reduce=[('sep_conv_5x5',0),('skip_connect',1),('skip_connect',0),('sep_conv_5x5',1),('sep_conv_3x3',0),('skip_connect',1),('dil_conv_5x5',0),('sep_conv_5x5',1)]" # ES TER top 8
  # archs = "normal=[('sep_conv_5x5', 0),('dil_conv_3x3', 1),('sep_conv_5x5', 1),('sep_conv_3x3', 2),('dil_conv_5x5', 0),('sep_conv_3x3', 3),('sep_conv_3x3', 0),('sep_conv_3x3', 3)],reduce=[('sep_conv_5x5', 0),('sep_conv_5x5', 1),('skip_connect', 0),('sep_conv_3x3', 0),('skip_connect', 0),('sep_conv_3x3', 1),('sep_conv_3x3', 0),('sep_conv_5x5', 1)]" # TER zcpt-2
  archs = archs.split('],')
  normal_arch, reduce_arch = archs[0] + ']', archs[1]
  genotype_name = f"Genotype({normal_arch},normal_concat=[2, 3, 4, 5],{reduce_arch},reduce_concat=[2, 3, 4, 5])"
  try:
    genotype = eval('genotypes.{}'.format(genotype_name))
  except AttributeError:
    print("{} is not specified in genotypes.py".format(genotype_name)) 
    sys.exit(1)

  out_dir = 'Result/fig/archs/TER-Score_C10'
  # out_dir = 'Result/fig/archs/TER-Score_IN'
  os.makedirs(out_dir, exist_ok=True)
  plot(genotype.normal, os.path.join(out_dir, "normal"))
  plot(genotype.reduce, os.path.join(out_dir, "reduction"))

