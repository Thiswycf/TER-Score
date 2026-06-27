import os
import sys
import numpy as np
import torch
import utils
import argparse
import torch.nn as nn
import torch.utils
import torchvision.transforms as transforms
import torch.backends.cudnn as cudnn
import h5py
import genotypes

from torch.autograd import Variable
from model import NetworkImageNet as Network
from torch.utils.data import Dataset, DataLoader
import torchvision.datasets as dset


class H5Dataset(Dataset):
    def __init__(self, h5_path, transform=None):
        self.h5_path = h5_path
        self.transform = transform
        # Open the h5 file and get the dataset length
        with h5py.File(h5_path, 'r') as f:
            self.length = len(f['images'])
    
    def __len__(self):
        return self.length
    
    def __getitem__(self, idx):
        # Reopen the file each time it is read
        with h5py.File(self.h5_path, 'r') as f:
            img = f['images'][idx]
            if self.transform:
                img = self.transform(img)
            return img, 0  # Returns 0 as the label, since we only need to test


def extract_genotype_from_log(log_path):
    """Extract genotype and arch parameters from log file"""
    with open(log_path, 'r') as f:
        lines = f.readlines()
        # Skip the first line and start reading from the second line
        line = lines[1].strip()
        i1 = line.index('arch=\"') + 6
        i2 = line.index('grad_clip=5.0') - 3
    arch = line[i1: i2]
    archs = arch.split('],')
    normal_arch, reduce_arch = archs[0] + ']', archs[1]
    genotype = f"Genotype({normal_arch},normal_concat=[2,3,4,5], {reduce_arch},reduce_concat=[2,3,4,5])"
    genotype = eval("genotypes.%s" % genotype)
    return genotype


parser = argparse.ArgumentParser("imagenet")
# parser.add_argument('--data', type=str, default='/your_path/data/ImageNet1k/', help='location of the data corpus')
parser.add_argument('--data', type=str, default='/home/usr_name/data/ImageNet1k', help='location of the data corpus')
parser.add_argument('--batch_size', type=int, default=64, help='batch size')
parser.add_argument('--report_freq', type=float, default=100, help='report frequency')
parser.add_argument('--gpu', type=str, default='0', help='gpu device id')
parser.add_argument('--init_channels', type=int, default=48, help='num of init channels')
parser.add_argument('--layers', type=int, default=14, help='total number of layers')
parser.add_argument('--model_root', type=str, default='EXP/=', help='root of pretrained model')
parser.add_argument('--model_path', type=str, default='EXP/model.pt', help='path of pretrained model')
parser.add_argument('--auxiliary', action='store_true', default=True, help='use auxiliary tower')
parser.add_argument('--drop_path_prob', type=float, default=0, help='drop path probability')
parser.add_argument('--seed', type=int, default=42, help='random seed')
parser.add_argument('--arch', type=str, default='DARTS', help='which architecture to use')
parser.add_argument('--num_worker', type=int, default=16, help='num worker')
args = parser.parse_args()

CLASSES = 1000

args.gpu = '4'
os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
args.model_root = 'Result/Real-Training/ImageNet1k/gt:94.762%/seed111/2025.05.30-14:35:35'
model_path = f'{args.model_root}/best_model.pt'
log_path = f'{args.model_root}/log.txt'


def main():
    if not torch.cuda.is_available():
        print('no gpu device available')
        sys.exit(1)

    np.random.seed(args.seed)
    # torch.cuda.set_device(args.gpu)
    cudnn.benchmark = True
    torch.manual_seed(args.seed)
    cudnn.enabled=True
    torch.cuda.manual_seed(args.seed)
    print(f"args = {args}")

    # Read genotype from log file
    genotype = extract_genotype_from_log(log_path)
    if genotype is None:
        print("Unable to read genotype from log file")
        sys.exit(1)

    model = Network(args.init_channels, CLASSES, args.layers, args.auxiliary, genotype)
    model = model.cuda()
    model.load_state_dict(torch.load(model_path)['model_state_dict'])

    print(f"param size = {utils.count_parameters_in_MB(model)}MB")

    criterion = nn.CrossEntropyLoss()
    criterion = criterion.cuda()

    # Using h5 dataset
    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        normalize,
    ])

    # valid_data = H5Dataset(os.path.join(args.data, 'val.h5'), transform=transform)
    # valid_queue = DataLoader(
    #     valid_data, batch_size=args.batch_size, shuffle=False, pin_memory=True, num_workers=4)
    validdir = os.path.join(args.data, 'val')
    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    valid_data = dset.ImageFolder(
      validdir,
      transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        normalize,
      ]))

    valid_queue = torch.utils.data.DataLoader(
      valid_data, batch_size=args.batch_size, shuffle=False, pin_memory=True, num_workers=args.num_worker)

    model.drop_path_prob = args.drop_path_prob
    valid_acc_top1, valid_acc_top5, valid_obj = infer(valid_queue, model, criterion)
    print(f'valid_acc_top1 {valid_acc_top1:.3f}%')
    print(f'valid_acc_top5 {valid_acc_top5:.3f}%')
    print(f'test error top1 {100 - valid_acc_top1:.3f}%')
    print(f'test error top5 {100 - valid_acc_top5:.3f}%')


def infer(valid_queue, model, criterion):
    objs = utils.AvgrageMeter()
    top1 = utils.AvgrageMeter()
    top5 = utils.AvgrageMeter()
    model.eval()

    for step, (input, target) in enumerate(valid_queue):
        with torch.no_grad():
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
            print(f'valid {step:03d} {objs.avg:e} {top1.avg} {top5.avg}')

    return top1.avg, top5.avg, objs.avg


if __name__ == '__main__':
    main() 
