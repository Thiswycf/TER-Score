# 5 epoches warm-up + cosine scheduler
import os
import sys
import numpy as np
import time
import torch
import utils
import glob
import json
import random
import logging
import argparse
import torch.nn as nn
import genotypes
import torch.utils
import h5py
from torch.utils.data import Dataset, DataLoader
import torchvision.datasets as dset
import torchvision.transforms as transforms
import torch.backends.cudnn as cudnn

# from torch.autograd import Variable
from model import NetworkImageNet as Network

from PIL import Image
import matplotlib.pyplot as plt
plt.rcParams['axes.unicode_minus'] = False  # Used to display minus sign normally


parser = argparse.ArgumentParser("imagenet")
parser.add_argument('--data', type=str, default='../../data/ImageNet1k/', help='location of the data corpus')
parser.add_argument('--batch_size', type=int, default=128, help='batch size')
parser.add_argument('--learning_rate', type=float, default=0.1, help='init learning rate')
parser.add_argument('--momentum', type=float, default=0.9, help='momentum')
parser.add_argument('--weight_decay', type=float, default=3e-5, help='weight decay')
parser.add_argument('--report_freq', type=float, default=100, help='report frequency')
parser.add_argument('--gpu', type=str, default='0', help='gpu device id')
parser.add_argument('--epochs', type=int, default=250, help='num of training epochs')
parser.add_argument('--init_channels', type=int, default=48, help='num of init channels')
parser.add_argument('--layers', type=int, default=14, help='total number of layers')
parser.add_argument('--auxiliary', action='store_true', default=True, help='use auxiliary tower')
parser.add_argument('--auxiliary_weight', type=float, default=0.4, help='weight for auxiliary loss')
parser.add_argument('--drop_path_prob', type=float, default=0., help='drop path probability')
parser.add_argument('--save', type=str, default='Result/Real-Training', help='experiment name')
parser.add_argument('--seed', type=int, default=42, help='random seed')
parser.add_argument('--arch', type=str, default=None, help='which architecture to use')
parser.add_argument('--grad_clip', type=float, default=5., help='gradient clipping')
parser.add_argument('--label_smooth', type=float, default=0.1, help='label smoothing')
parser.add_argument('--gamma', type=float, default=0.97, help='learning rate decay')
parser.add_argument('--decay_period', type=int, default=1, help='epochs between two learning rate decays')
parser.add_argument('--parallel', action='store_true', default=False, help='data parallelism')
parser.add_argument('--num_worker', type=int, default=8, help='num worker')
parser.add_argument('--resume_path', type=str, default=None, help='path to checkpoint')
parser.add_argument('--zerocost_pt_path', type=str, default=None, help='ZeroCost-PT network path')
args = parser.parse_args()

os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu

# args.save = 'eval-{}-{}'.format(args.save, time.strftime("%Y%m%d-%H%M%S"))
# utils.create_exp_dir(args.save, scripts_to_save=glob.glob('*.py'))


if args.zerocost_pt_path is None:
    if args.arch is not None:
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

if args.resume_path is None:
    sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    from SearchSpace import SearchSpace
    ss = SearchSpace.SearchSpace({'ss': 'nb301'})
    ground_truth = ss.performance_model.predict(config=genotype, representation="genotype", with_noise=True)
else:
    ground_truth = -1

# args.save = 'eval-{}-{}'.format(args.save, time.strftime("%Y%m%d-%H%M%S"))
# args.save = f'{args.save}/seed{args.seed}/{time.strftime("%Y.%m.%d-%H:%M:%S")}'
def extract_genotype_from_log(log_path):
    """Extract genotype and arch parameters from the log file"""
    with open(log_path, 'r') as f:
        lines = f.readlines()
        # Skip the first line, start reading from the second line
        line = lines[1].strip()
        i1 = line.index('arch=\"') + 6
        i2 = line.index('grad_clip=5.0') - 3
    arch = line[i1: i2]
    archs = arch.split('],')
    normal_arch, reduce_arch = archs[0] + ']', archs[1]
    genotype = f"Genotype({normal_arch},normal_concat=[2,3,4,5], {reduce_arch},reduce_concat=[2,3,4,5])"
    genotype = eval("genotypes.%s" % genotype)
    return genotype
def extract_genotype_from_zcpt(log_path):
    """Extract genotype and arch parameters from the log file"""
    with open(log_path, 'r') as f:
        lines = f.readlines()
        # Skip the first line, start reading from the second line
        line = lines[1].strip()
        i1 = line.index('zerocost_pt_path=\'') + 18
        i2 = line.index('\')')
    zerocost_pt_path = line[i1: i2]
    assert os.path.exists(zerocost_pt_path), zerocost_pt_path
    with open(zerocost_pt_path, 'r') as save_file:
        networks_pool = json.load(save_file)
    genotype_config = json.loads(networks_pool['networks'])
    genotype = genotypes.Genotype(normal=genotype_config['normal'], normal_concat=genotype_config['normal_concat'],
                                  reduce=genotype_config['reduce'], reduce_concat=genotype_config['reduce_concat'])
    return genotype

if args.resume_path is not None: # If resume_path is not None, extract genotype and seed from resume_path, and set save path
  assert args.resume_path.endswith('best_model.pt'), 'Resume path must end with best_model.pt'
  args.save = os.path.dirname(args.resume_path)
  if 'seed' in args.save:
    seed = []
    i = args.save.find('seed')+4
    while i < len(args.save) and args.save[i].isdigit():
      seed.append(args.save[i])
      i += 1
    args.seed = int(''.join(seed))
  log_path = os.path.join(args.save, 'log.txt')
  try:
    genotype = extract_genotype_from_log(log_path)
  except ValueError:
    genotype = extract_genotype_from_zcpt(log_path)
else:
  args.save = f'{args.save}/ImageNet1k/gt:{ground_truth:.3f}%/seed{args.seed}/{time.strftime("%Y.%m.%d-%H:%M:%S")}'
  utils.create_exp_dir(args.save)

log_format = '%(asctime)s %(message)s'
logging.basicConfig(stream=sys.stdout, level=logging.INFO,
    format=log_format, datefmt='%m/%d %I:%M:%S %p')
fh = logging.FileHandler(os.path.join(args.save, 'log.txt'))
fh.setFormatter(logging.Formatter(log_format))
logging.getLogger().addHandler(fh)

if args.resume_path is not None:
  logging.info(f'Resuming training from checkpoint: {args.resume_path}')

CLASSES = 1000

class CrossEntropyLabelSmooth(nn.Module):

  def __init__(self, num_classes, epsilon):
    super(CrossEntropyLabelSmooth, self).__init__()
    self.num_classes = num_classes
    self.epsilon = epsilon
    self.logsoftmax = nn.LogSoftmax(dim=1)

  def forward(self, inputs, targets):
    log_probs = self.logsoftmax(inputs)
    targets = torch.zeros_like(log_probs).scatter_(1, targets.unsqueeze(1), 1)
    targets = (1 - self.epsilon) * targets + self.epsilon / self.num_classes
    loss = (-targets * log_probs).mean(0).sum()
    return loss

class H5Dataset(Dataset):
    def __init__(self, h5_path, transform=None):
        self.h5_path = h5_path      # Save path
        self.transform = transform
        with h5py.File(self.h5_path, 'r') as f:  # Open only once to get length
            self.length = len(f['images'])

    def __len__(self):
        return self.length

    def __getitem__(self, index):
        with h5py.File(self.h5_path, 'r') as f:
            image = f['images'][index]
            label = f['labels'][index]
        image = Image.fromarray(image)
        if self.transform:
            image = self.transform(image)

        return image, label

  
def set_seed(seed=0):
    random.seed(seed)
    np.random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    cudnn.deterministic = True
    cudnn.benchmark = False

def main():
  if not torch.cuda.is_available():
    logging.info('no gpu device available')
    sys.exit(1)

  set_seed(args.seed)
  logging.info('gpu device = %s' % args.gpu)
  logging.info("args = %s", args)

  # genotype = eval("genotypes.%s" % args.arch)
  model = Network(args.init_channels, CLASSES, args.layers, args.auxiliary, genotype)
  model.drop_path_prob = args.drop_path_prob
  if args.parallel:
    model = nn.DataParallel(model).cuda()
  else:
    model = model.cuda()

  logging.info("param size = %fMB", utils.count_parameters_in_MB(model))

  criterion = nn.CrossEntropyLoss()
  criterion = criterion.cuda()
  criterion_smooth = CrossEntropyLabelSmooth(CLASSES, args.label_smooth)
  criterion_smooth = criterion_smooth.cuda()

  optimizer = torch.optim.SGD(
    model.parameters(),
    args.learning_rate,
    momentum=args.momentum,
    weight_decay=args.weight_decay
    )

#   scheduler = torch.optim.lr_scheduler.StepLR(optimizer, args.decay_period, gamma=args.gamma)
  scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, float(args.epochs))

  # If a checkpoint exists, load the model and optimizer state
  start_epoch = 0
  best_acc_top1 = 0
  if args.resume_path is not None:
    if os.path.isfile(args.resume_path):
      logging.info(f"=> loading checkpoint '{args.resume_path}'")
      checkpoint = torch.load(args.resume_path)
      start_epoch = checkpoint['epoch']
      model.load_state_dict(checkpoint['model_state_dict'])
      optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
      scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
      best_acc_top1 = checkpoint['best_acc']
      logging.info(f"=> loaded checkpoint '{args.resume_path}' (epoch {start_epoch})")
    else:
      logging.info(f"=> no checkpoint found at '{args.resume_path}'")

  normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

  traindir = os.path.join(args.data, 'train')
  validdir = os.path.join(args.data, 'val')
  train_data = dset.ImageFolder(
    traindir,
    transforms.Compose([
      transforms.RandomResizedCrop(224),
      transforms.RandomHorizontalFlip(),
      transforms.ColorJitter(
        brightness=0.4,
        contrast=0.4,
        saturation=0.4,
        hue=0.2),
      transforms.ToTensor(),
      normalize,
    ]))
  valid_data = dset.ImageFolder(
    validdir,
    transforms.Compose([
      transforms.Resize(256),
      transforms.CenterCrop(224),
      transforms.ToTensor(),
      normalize,
    ]))

  train_queue = torch.utils.data.DataLoader(
    train_data, batch_size=args.batch_size, shuffle=True, pin_memory=True, num_workers=args.num_worker)

  valid_queue = torch.utils.data.DataLoader(
    valid_data, batch_size=args.batch_size, shuffle=False, pin_memory=True, num_workers=args.num_worker)

  # from foresight.dataset import get_dataloaders
  # train_queue, valid_queue = get_dataloaders(
  #   train_batch_size=args.batch_size,
  #   test_batch_size=args.batch_size,
  #   dataset='ImageNet1k',
  #   num_workers=args.num_worker,
  # )

  # train_data = H5Dataset(os.path.join(args.data, 'train-256.h5'),
  #   transforms.Compose([
  #     transforms.RandomResizedCrop(224),
  #     transforms.RandomHorizontalFlip(),
  #     transforms.ColorJitter(
  #       brightness=0.4,
  #       contrast=0.4,
  #       saturation=0.4,
  #       hue=0.2),
  #     transforms.ToTensor(),
  #     normalize,
  #   ]))
  # train_queue = DataLoader(
  #   train_data, batch_size=args.batch_size, shuffle=True, pin_memory=True, num_workers=args.num_worker)
  # valid_data = H5Dataset(os.path.join(args.data, 'val-256.h5'),
  #   transform=transforms.Compose([
  #     transforms.Resize(256),
  #     transforms.CenterCrop(224),
  #     transforms.ToTensor(),
  #     normalize,
  #   ]))
  # valid_queue = DataLoader(
  #   valid_data, batch_size=args.batch_size, shuffle=False, pin_memory=True, num_workers=args.num_worker)

  # save chart
  file_name = 'training_curves'
  if args.resume_path:
     file_name += '_resume'
     index = 0
     while os.path.exists(os.path.join(args.save, f'{file_name}_{index}.png')):
         index += 1
     file_name += f'_{index}'
  file_name = os.path.join(args.save, f'{file_name}.png')

  train_acc_list = []
  valid_acc_list = []
  epoch_times = []
  for epoch in range(start_epoch, args.epochs):
    epoch_start_time = time.time()
    logging.info('epoch %d', epoch)

    warmup_epoch = args.epochs // 50
    if epoch < warmup_epoch:
        warmup_lr = args.learning_rate * float(epoch + 1) / warmup_epoch
        for param_group in optimizer.param_groups:
            param_group['lr'] = warmup_lr

    model.drop_path_prob = args.drop_path_prob * epoch / args.epochs

    train_acc, train_obj = train(train_queue, model, criterion_smooth, optimizer, valid_queue)
    logging.info('train_acc %f', train_acc)
    scheduler.step()
    logging.info('lr %e', scheduler.get_last_lr()[0])

    valid_acc_top1, valid_acc_top5, valid_obj = infer(valid_queue, model, criterion)
    logging.info('valid_acc_top1 %f', valid_acc_top1)
    logging.info('valid_acc_top5 %f', valid_acc_top5)
    
    epoch_time = time.time() - epoch_start_time
    epoch_times.append(epoch_time)
    avg_epoch_time = sum(epoch_times) / len(epoch_times)
    remaining_epochs = args.epochs - epoch - 1
    estimated_remaining_time = avg_epoch_time * remaining_epochs

    if valid_acc_top1 > best_acc_top1:
        print(f'Saving best model with val accuracy: {valid_acc_top1:.2f}%')
        best_acc_top1 = valid_acc_top1
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
            'best_acc': best_acc_top1,
        }, os.path.join(args.save, 'best_model.pt'))
        logging.info(f'Saving best model with valid_acc_top1 accuracy: {valid_acc_top1:.2f}%')
    train_acc_list.append(train_acc)
    valid_acc_list.append(valid_acc_top1)

    plot_training_curves(train_acc_list, valid_acc_list, epoch, args.epochs, args.save, estimated_remaining_time, file_name, start_epoch=start_epoch)


def train(train_queue, model, criterion, optimizer, valid_queue):
  objs = utils.AvgrageMeter()
  top1 = utils.AvgrageMeter()
  top5 = utils.AvgrageMeter()
  model.train()

  for step, (input, target) in enumerate(train_queue):
    model.train()
    # input = Variable(input).cuda()
    # target = Variable(target).cuda(async=True)
    with torch.no_grad():
        input = input.cuda()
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
      
    # if step % (3 * args.report_freq) == 0: # debug
    #   valid_acc_top1, valid_acc_top5, valid_obj = infer(valid_queue, model, criterion)
    #   logging.info('valid_acc_top1 %f', valid_acc_top1)
    #   logging.info('valid_acc_top5 %f', valid_acc_top5)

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
      input = input.cuda()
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

  return top1.avg, top5.avg, objs.avg
 
def format_time(seconds):
    """
    Convert seconds to a readable time format (xxhxxmxxs)
    
    Args:
        seconds: total seconds
    
    Returns:
        str: formatted time string
    """
    days = int(seconds // (3600 * 24))
    hours = int((seconds % (3600 * 24)) // 3600)
    minutes = int((seconds % 3600) // 60)
    seconds = int(seconds % 60)
    if days > 0:
        return f"{days:02d}d:{hours:02d}h:{minutes:02d}m:{seconds:02d}s"
    elif hours > 0:
        return f"{hours:02d}h:{minutes:02d}m:{seconds:02d}s"
    elif minutes > 0:
        return f"{minutes:02d}m:{seconds:02d}s"
    else:
        return f"{seconds:02d}s"

def plot_training_curves(train_acc_list, test_acc_list, epoch, total_epochs, save_dir, estimated_remaining_time, file_name, start_epoch=0):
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

    indices = np.arange(start_epoch, start_epoch + len(train_acc_list))
    
    plt.figure(figsize=(10, 6))
    plt.plot(indices, train_acc_list, label='Training Accuracy', color='#2878B5', linewidth=2)
    plt.plot(indices, test_acc_list, label='Test Accuracy', color='#9AC9DB', linewidth=2)
    
    # Create multi-line title, separated by \n
    title = (
        f'Training Progress (Epoch {epoch+1}/{total_epochs})\n'
        f'Best Test Acc: {best_test_acc:.2f}% at Epoch {start_epoch+best_epoch+1}\n'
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
    plt.savefig(file_name, dpi=300, bbox_inches='tight')
    plt.close()


if __name__ == '__main__':
  main()
