import os
import sys
import time
import glob
import json
import numpy as np
import torch
import utils
import logging
import argparse
import torch.nn as nn
import genotypes
import torch.utils
import torchvision.datasets as dset
import torch.backends.cudnn as cudnn

# from torch.autograd import Variable
from model import NetworkCIFAR as Network

import matplotlib.pyplot as plt
plt.rcParams['axes.unicode_minus'] = False  # Used to display minus sign normally

# python darts-master/cnn/train.py --gpu 0

parser = argparse.ArgumentParser("cifar")
parser.add_argument('--data', type=str, default='../../data', help='location of the data corpus')
parser.add_argument('--dataset', type=str, default='cifar10', help='choose dataset')
parser.add_argument('--batch_size', type=int, default=96, help='batch size')
parser.add_argument('--learning_rate', type=float, default=0.025, help='init learning rate')
parser.add_argument('--momentum', type=float, default=0.9, help='momentum')
parser.add_argument('--weight_decay', type=float, default=3e-4, help='weight decay')
parser.add_argument('--report_freq', type=float, default=50, help='report frequency')
parser.add_argument('--gpu', type=int, default=0, help='gpu device id')
parser.add_argument('--epochs', type=int, default=600, help='num of training epochs')
parser.add_argument('--init_channels', type=int, default=36, help='num of init channels')
parser.add_argument('--layers', type=int, default=20, help='total number of layers')
parser.add_argument('--model_path', type=str, default='saved_models', help='path to save the model')
parser.add_argument('--auxiliary', action='store_true', default=True, help='use auxiliary tower')
parser.add_argument('--auxiliary_weight', type=float, default=0.4, help='weight for auxiliary loss')
parser.add_argument('--cutout', action='store_true', default=True, help='use cutout')
parser.add_argument('--cutout_length', type=int, default=16, help='cutout length')
parser.add_argument('--drop_path_prob', type=float, default=0.2, help='drop path probability')
parser.add_argument('--save', type=str, default='Result/Real-Training', help='experiment name')
parser.add_argument('--seed', type=int, default=42, help='random seed')
parser.add_argument('--arch', type=str, default='DARTS', help='which architecture to use')
parser.add_argument('--grad_clip', type=float, default=5, help='gradient clipping')
parser.add_argument('--note', type=str, default=None, help='additional note')
parser.add_argument('--zerocost_pt_path', type=str, default=None, help='ZeroCost-PT network path')
args = parser.parse_args()

os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)


if args.zerocost_pt_path is None:
    archs = args.arch.split('],')
    normal_arch, reduce_arch = archs[0] + ']', archs[1]
    genotype = f"Genotype({normal_arch},normal_concat=[2, 3, 4, 5],{reduce_arch},reduce_concat=[2, 3, 4, 5])"
    genotype = eval("genotypes.%s" % genotype)
else:
    assert os.path.exists(args.zerocost_pt_path), args.zerocost_pt_path
    with open(args.zerocost_pt_path, 'r') as save_file:
        networks_pool = json.load(save_file)
    genotype_config = json.loads(networks_pool['networks'])
    genotype = genotypes.Genotype(normal=genotype_config['normal'], normal_concat=genotype_config['normal_concat'],
                                  reduce=genotype_config['reduce'], reduce_concat=genotype_config['reduce_concat'])
    if 'cifar10_' in args.zerocost_pt_path:
        args.dataset = 'cifar10'
    elif 'cifar100_' in args.zerocost_pt_path:
        args.dataset = 'cifar100'
    else:
        raise ValueError(f"Unsupported dataset from zerocost_pt_path: {args.zerocost_pt_path}")

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from SearchSpace import SearchSpace
ss = SearchSpace.SearchSpace({'ss': 'nb301'})
ground_truth = ss.performance_model.predict(config=genotype, representation="genotype", with_noise=True)
# ground_truth = -1

# args.save = 'eval-{}-{}'.format(args.save, time.strftime("%Y%m%d-%H%M%S"))
# args.save = f'{args.save}/seed{args.seed}/{time.strftime("%Y.%m.%d-%H:%M:%S")}'
if args.note is None:
    args.save = f'{args.save}/{args.dataset}/gt:{ground_truth:.3f}%/seed{args.seed}/{time.strftime("%Y.%m.%d-%H:%M:%S")}'
else:
    args.save = f'{args.save}/{args.dataset}/comparision/{args.note}/gt:{ground_truth:.3f}%/{time.strftime("%Y.%m.%d-%H:%M:%S")}'
utils.create_exp_dir(args.save)

log_format = '%(asctime)s %(message)s'
logging.basicConfig(stream=sys.stdout, level=logging.INFO,
    format=log_format, datefmt='%m/%d %I:%M:%S %p')
fh = logging.FileHandler(os.path.join(args.save, 'log.txt'))
fh.setFormatter(logging.Formatter(log_format))
logging.getLogger().addHandler(fh)

if args.dataset == 'cifar100':
    CIFAR_CLASSES = 100
    args.init_channels = 16
    # args.init_channels = 36
    args.data += '/cifar100'
elif args.dataset == 'cifar10':
    CIFAR_CLASSES = 10
    args.init_channels = 36
    args.data += '/cifar10'
else:
    raise ValueError(f"Unsupported dataset: {args.dataset}")


def main():
  if not torch.cuda.is_available():
    logging.info('no gpu device available')
    sys.exit(1)

  np.random.seed(args.seed)
#   torch.cuda.set_device(args.gpu)
  cudnn.benchmark = True
  torch.manual_seed(args.seed)
  cudnn.enabled=True
  torch.cuda.manual_seed(args.seed)
  logging.info('gpu device = %d' % args.gpu)
  logging.info("args = %s", args)

#   genotype = eval("genotypes.%s" % args.arch)
  model = Network(args.init_channels, CIFAR_CLASSES, args.layers, args.auxiliary, genotype)
  model = model.cuda()

  logging.info("param = %fMB", utils.count_parameters_in_MB(model))
  
  from ZeroShotProxy.compute_flops_score import compute_nas_score 
  model.eval()
  flops = compute_nas_score(model, torch.randn(1, 3, 32, 32).cuda()) * 1e3
  logging.info('flops = %fM', flops)

  criterion = nn.CrossEntropyLoss()
  criterion = criterion.cuda()
  optimizer = torch.optim.SGD(
      model.parameters(),
      args.learning_rate,
      momentum=args.momentum,
      weight_decay=args.weight_decay
      )

  # train_transform, valid_transform = utils._data_transforms_cifar10(args)
  # train_data = dset.CIFAR10(root=args.data, train=True, download=True, transform=train_transform)
  # valid_data = dset.CIFAR10(root=args.data, train=False, download=True, transform=valid_transform)
  if args.dataset == 'cifar10':
      train_transform, valid_transform = utils._data_transforms_cifar10(args)
      train_data = dset.CIFAR10(root=args.data, train=True, download=True, transform=train_transform)
      valid_data = dset.CIFAR10(root=args.data, train=False, download=True, transform=valid_transform)
  elif args.dataset == 'cifar100':
      train_transform, valid_transform = utils._data_transforms_cifar100(args)
      train_data = dset.CIFAR100(root=args.data, train=True, download=True, transform=train_transform)
      valid_data = dset.CIFAR100(root=args.data, train=False, download=True, transform=valid_transform)

  train_queue = torch.utils.data.DataLoader(
      train_data, batch_size=args.batch_size, shuffle=True, pin_memory=True, num_workers=2)

  valid_queue = torch.utils.data.DataLoader(
      valid_data, batch_size=args.batch_size, shuffle=False, pin_memory=True, num_workers=2)

  scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, float(args.epochs))

  train_acc_list = []
  valid_acc_list = []
  epoch_times = []
  best_acc = 0.0
  for epoch in range(args.epochs):
    epoch_start_time = time.time()
    logging.info('epoch %d', epoch)
    model.drop_path_prob = args.drop_path_prob * epoch / args.epochs

    train_acc, train_obj = train(train_queue, model, criterion, optimizer)
    logging.info('train_acc %f', train_acc)

    valid_acc, valid_obj = infer(valid_queue, model, criterion)
    logging.info('valid_acc %f', valid_acc)

    scheduler.step()
    logging.info('lr %e', scheduler.get_last_lr()[0])
    
    epoch_time = time.time() - epoch_start_time
    epoch_times.append(epoch_time)
    avg_epoch_time = sum(epoch_times) / len(epoch_times)
    remaining_epochs = args.epochs - epoch - 1
    estimated_remaining_time = avg_epoch_time * remaining_epochs
    if valid_acc > best_acc:
        print(f'Saving best model with val accuracy: {valid_acc:.2f}%')
        best_acc = valid_acc
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
            'best_acc': best_acc,
        }, os.path.join(args.save, 'best_model.pt'))
        logging.info(f'Saving best model with val accuracy: {valid_acc:.2f}%')
    train_acc_list.append(train_acc)
    valid_acc_list.append(valid_acc)

    plot_training_curves(train_acc_list, valid_acc_list, epoch, args.epochs, args.save, estimated_remaining_time)


def train(train_queue, model, criterion, optimizer):
  objs = utils.AvgrageMeter()
  top1 = utils.AvgrageMeter()
  top5 = utils.AvgrageMeter()
  model.train()

  for step, (input, target) in enumerate(train_queue):
    # input = Variable(input).cuda()
    # target = Variable(target).cuda(async=True)
    with torch.no_grad():
        input = input.cuda(non_blocking=True)
        target = target.cuda(non_blocking=True)

    optimizer.zero_grad()
    logits, logits_aux = model(input)
    loss = criterion(logits, target)
    if args.auxiliary:
      loss_aux = criterion(logits_aux, target)
      loss += args.auxiliary_weight*loss_aux
    loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
    optimizer.step()

    prec1, prec5 = utils.accuracy(logits, target, topk=(1, 5))
    n = input.size(0)
    objs.update(loss.item(), n)
    top1.update(prec1.item(), n)
    top5.update(prec5.item(), n)

    if step % args.report_freq == 0:
      logging.info('train %03d %e %f %f', step, objs.avg, top1.avg, top5.avg)

  return top1.avg, objs.avg


def infer(valid_queue, model, criterion):
    objs = utils.AvgrageMeter()
    top1 = utils.AvgrageMeter()
    top5 = utils.AvgrageMeter()
    model.eval()

    with torch.no_grad():
        for step, (input, target) in enumerate(valid_queue):
            # input = Variable(input, volatile=True).cuda()
            # target = Variable(target, volatile=True).cuda(async=True)
            input = input.cuda(non_blocking=True)
            target = target.cuda(non_blocking=True)
    
            logits, _ = model(input)
            loss = criterion(logits, target)
    
            prec1, prec5 = utils.accuracy(logits, target, topk=(1, 5))
            n = input.size(0)
            objs.update(loss.item(), n)
            top1.update(prec1.item(), n)
            top5.update(prec5.item(), n)
    
            if step % args.report_freq == 0:
              logging.info('valid %03d %e %f %f', step, objs.avg, top1.avg, top5.avg)

    return top1.avg, objs.avg
  
def format_time(seconds):
    """
    Convert seconds to a readable time format (xxhxxmxxs)
    
    Args:
        seconds: total seconds
    
    Returns:
        str: formatted time string
    """
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    seconds = int(seconds % 60)
    if hours > 0:
        return f"{hours:02d}h:{minutes:02d}m:{seconds:02d}s"
    elif minutes > 0:
        return f"{minutes:02d}m:{seconds:02d}s"
    else:
        return f"{seconds:02d}s"


def plot_training_curves(train_acc_list, test_acc_list, epoch, total_epochs, save_dir, estimated_remaining_time):
    """
    Plot training curves and save
    
    Args:
        train_acc_list: training accuracy list
        test_acc_list: validation accuracy list
        epoch: current epoch
        total_epochs: total number of epochs
        save_dir: save directory
        estimated_remaining_time: estimated remaining time (seconds)
    """
    # Calculate the best validation accuracy and its corresponding epoch
    best_test_acc = max(test_acc_list)
    best_epoch = test_acc_list.index(best_test_acc)
    
    plt.figure(figsize=(10, 6))
    plt.plot(train_acc_list, label='Training Accuracy', color='#2878B5', linewidth=2)
    plt.plot(test_acc_list, label='Test Accuracy', color='#9AC9DB', linewidth=2)
    
    # Create multi-line title, separated by \n
    title = (
        f'Training Progress (Epoch {epoch+1}/{total_epochs})\n'
        f'Best Test Acc: {best_test_acc:.2f}% at Epoch {best_epoch+1}\n'
        f'Estimated Remaining Time: {format_time(estimated_remaining_time)}'
    )
    
    plt.title(title, fontsize=14, pad=25)  # Increase font size and padding
    plt.xlabel('Epochs', fontsize=12)
    plt.ylabel('Accuracy (%)', fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.legend(fontsize=11, loc='lower right')  # Place legend in the lower right corner
    
    # Set background style
    plt.gca().set_facecolor('#f8f9fa')
    plt.grid(True, linestyle='--', alpha=0.7)
    
    # Adjust layout to ensure the title is not cut off
    plt.tight_layout()
    
    # Save the chart
    plt.savefig(os.path.join(save_dir, 'training_curves.png'), dpi=300, bbox_inches='tight')
    plt.close()


if __name__ == '__main__':
  main()

