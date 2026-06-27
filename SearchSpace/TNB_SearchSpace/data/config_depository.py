import numpy as np
import torch
from . import load_ops


def get_jigsaw_configs():
    cfg = {}

    cfg['task_name'] = 'jigsaw'

    # cfg['input_dim'] = (255, 255)
    cfg['input_dim'] = (128, 128)
    cfg['target_num_channels'] = 9

    # cfg['dataset_dir'] = '/your_path/data/Taskonomy'
    cfg['dataset_dir'] = '/home/usr_name/data/Taskonomy'
    cfg['data_split_dir'] = cfg['dataset_dir']

    cfg['train_filenames'] = 'train_split.json'
    cfg['val_filenames'] = 'val_split.json'
    cfg['test_filenames'] = 'test_split.json'

    cfg['target_dim'] = 1000
    cfg['target_load_fn'] = load_ops.random_jigsaw_permutation
    cfg['target_load_kwargs'] = {'classes': cfg['target_dim']}

    cfg['train_transform_fn'] = load_ops.Compose(cfg['task_name'], [
        load_ops.ToPILImage(),
        load_ops.Resize(list(cfg['input_dim'])),
        load_ops.RandomHorizontalFlip(0.5),
        load_ops.ColorJitter(brightness=0.2, contrast=0.2,
                             saturation=0.2, hue=0.1),
        load_ops.RandomGrayscale(0.3),
        # load_ops.MakeJigsawPuzzle(classes=cfg['target_dim'], mode='max', tile_dim=(64, 64), centercrop=0.9, norm=False,
        #                           totensor=True),
        load_ops.MakeJigsawPuzzle(classes=cfg['target_dim'], mode='max', tile_dim=(32, 32), centercrop=0.9, norm=False,
                                  totensor=True),
    ])

    cfg['val_transform_fn'] = load_ops.Compose(cfg['task_name'], [
        load_ops.ToPILImage(),
        load_ops.Resize(list(cfg['input_dim'])),
        load_ops.RandomHorizontalFlip(0.5),
        load_ops.ColorJitter(brightness=0.2, contrast=0.2,
                             saturation=0.2, hue=0.1),
        load_ops.RandomGrayscale(0.3),
        # load_ops.MakeJigsawPuzzle(classes=cfg['target_dim'], mode='max', tile_dim=(64, 64), centercrop=0.9, norm=False,
        #                           totensor=True),
        load_ops.MakeJigsawPuzzle(classes=cfg['target_dim'], mode='max', tile_dim=(32, 32), centercrop=0.9, norm=False,
                                  totensor=True),
    ])

    cfg['test_transform_fn'] = load_ops.Compose(cfg['task_name'], [
        load_ops.ToPILImage(),
        load_ops.Resize(list(cfg['input_dim'])),
        load_ops.RandomHorizontalFlip(0.5),
        load_ops.ColorJitter(brightness=0.2, contrast=0.2,
                             saturation=0.2, hue=0.1),
        load_ops.RandomGrayscale(0.3),
        # load_ops.MakeJigsawPuzzle(classes=cfg['target_dim'], mode='max', tile_dim=(64, 64), centercrop=0.9, norm=False,
        #                           totensor=True),
        load_ops.MakeJigsawPuzzle(classes=cfg['target_dim'], mode='max', tile_dim=(32, 32), centercrop=0.9, norm=False,
                                  totensor=True),
    ])
    return cfg


def get_class_object_configs():
    cfg = {}

    cfg['task_name'] = 'class_object'

    cfg['input_dim'] = (128, 128)
    cfg['input_num_channels'] = 3

    # cfg['dataset_dir'] = '/your_path/data/Taskonomy'
    cfg['dataset_dir'] = '/home/usr_name/data/Taskonomy'
    cfg['data_split_dir'] = cfg['dataset_dir']

    cfg['train_filenames'] = 'train_split.json'
    cfg['val_filenames'] = 'val_split.json'
    cfg['test_filenames'] = 'test_split.json'

    cfg['target_dim'] = 75

    cfg['target_load_fn'] = load_ops.load_class_object_logits

    cfg['target_load_kwargs'] = {'selected': True if cfg['target_dim'] < 1000 else False,
                                #  'final5k': True if cfg['data_split_dir'].split('/')[-1] == 'final5k' else False}
                                 'final5k': True}

    cfg['demo_kwargs'] = {'selected': True if cfg['target_dim'] < 1000 else False,
                        #   'final5k': True if cfg['data_split_dir'].split('/')[-1] == 'final5k' else False}
                          'final5k': True}

    cfg['normal_params'] = {'mean': [0.5224, 0.5222,
                                     0.5221], 'std': [0.2234, 0.2235, 0.2236]}

    cfg['train_transform_fn'] = load_ops.Compose(cfg['task_name'], [
        load_ops.ToPILImage(),
        load_ops.Resize(list(cfg['input_dim'])),
        load_ops.RandomHorizontalFlip(0.5),
        load_ops.ColorJitter(brightness=0.2, contrast=0.2,
                             saturation=0.2, hue=0.1),
        load_ops.ToTensor(),
        load_ops.Normalize(**cfg['normal_params']),
    ])

    cfg['val_transform_fn'] = load_ops.Compose(cfg['task_name'], [
        load_ops.ToPILImage(),
        load_ops.Resize(list(cfg['input_dim'])),
        load_ops.ToTensor(),
        load_ops.Normalize(**cfg['normal_params']),
    ])

    cfg['test_transform_fn'] = load_ops.Compose(cfg['task_name'], [
        load_ops.ToPILImage(),
        load_ops.Resize(list(cfg['input_dim'])),
        load_ops.ToTensor(),
        load_ops.Normalize(**cfg['normal_params']),
    ])
    return cfg


def get_class_scene_configs():
    cfg = {}

    cfg['task_name'] = 'class_scene'

    cfg['input_dim'] = (128, 128)
    cfg['input_num_channels'] = 3

    # cfg['dataset_dir'] = '/your_path/data/Taskonomy'
    cfg['dataset_dir'] = '/home/usr_name/data/Taskonomy'
    cfg['data_split_dir'] = cfg['dataset_dir']

    cfg['train_filenames'] = 'train_split.json'
    cfg['val_filenames'] = 'val_split.json'
    cfg['test_filenames'] = 'test_split.json'

    cfg['target_dim'] = 47

    cfg['target_load_fn'] = load_ops.load_class_scene_logits

    cfg['target_load_kwargs'] = {'selected': True if cfg['target_dim'] < 365 else False,
                                #  'final5k': True if cfg['data_split_dir'].split('/')[-1] == 'final5k' else False}
                                 'final5k': True}

    cfg['demo_kwargs'] = {'selected': True if cfg['target_dim'] < 365 else False,
                        #   'final5k': True if cfg['data_split_dir'].split('/')[-1] == 'final5k' else False}
                          'final5k': True}

    cfg['normal_params'] = {'mean': [0.5224, 0.5222,
                                     0.5221], 'std': [0.2234, 0.2235, 0.2236]}

    cfg['train_transform_fn'] = load_ops.Compose(cfg['task_name'], [
        load_ops.ToPILImage(),
        load_ops.Resize(list(cfg['input_dim'])),
        load_ops.RandomHorizontalFlip(0.5),
        load_ops.ColorJitter(brightness=0.2, contrast=0.2,
                             saturation=0.2, hue=0.1),
        load_ops.ToTensor(),
        load_ops.Normalize(**cfg['normal_params']),
    ])

    cfg['val_transform_fn'] = load_ops.Compose(cfg['task_name'], [
        load_ops.ToPILImage(),
        load_ops.Resize(list(cfg['input_dim'])),
        load_ops.ToTensor(),
        load_ops.Normalize(**cfg['normal_params']),
    ])

    cfg['test_transform_fn'] = load_ops.Compose(cfg['task_name'], [
        load_ops.ToPILImage(),
        load_ops.Resize(list(cfg['input_dim'])),
        load_ops.ToTensor(),
        load_ops.Normalize(**cfg['normal_params']),
    ])
    return cfg


def get_autoencoder_configs():
    cfg = {}

    cfg['task_name'] = 'autoencoder'

    cfg['input_dim'] = (128, 128)
    cfg['input_num_channels'] = 3

    cfg['target_dim'] = (128, 128)
    cfg['target_channel'] = 3

    # cfg['dataset_dir'] = '/your_path/data/Taskonomy'
    cfg['dataset_dir'] = '/home/usr_name/data/Taskonomy'
    cfg['data_split_dir'] = cfg['dataset_dir']

    cfg['train_filenames'] = 'train_split.json'
    cfg['val_filenames'] = 'val_split.json'
    cfg['test_filenames'] = 'test_split.json'

    cfg['target_load_fn'] = load_ops.load_raw_img_label
    cfg['target_load_kwargs'] = {}

    cfg['normal_params'] = {'mean': [0.5, 0.5, 0.5], 'std': [0.5, 0.5, 0.5]}

    cfg['train_transform_fn'] = load_ops.Compose(cfg['task_name'], [
        load_ops.ToPILImage(),
        load_ops.Resize(list(cfg['input_dim'])),
        load_ops.RandomHorizontalFlip(0.5),
        load_ops.ColorJitter(brightness=0.2, contrast=0.2,
                             saturation=0.2, hue=0.1),
        load_ops.ToTensor(),
        load_ops.Normalize(**cfg['normal_params']),
    ])

    cfg['val_transform_fn'] = load_ops.Compose(cfg['task_name'], [
        load_ops.ToPILImage(),
        load_ops.Resize(list(cfg['input_dim'])),
        load_ops.ToTensor(),
        load_ops.Normalize(**cfg['normal_params']),
    ])

    cfg['test_transform_fn'] = load_ops.Compose(cfg['task_name'], [
        load_ops.ToPILImage(),
        load_ops.Resize(list(cfg['input_dim'])),
        load_ops.ToTensor(),
        load_ops.Normalize(**cfg['normal_params']),
    ])
    return cfg


def get_segmentsemantic_configs():
    cfg = {}

    cfg['task_name'] = 'segmentsemantic'

    cfg['input_dim'] = (128, 128)
    cfg['input_num_channels'] = 3

    cfg['target_dim'] = (128, 128)
    cfg['target_num_channel'] = 17

    # cfg['dataset_dir'] = '/your_path/data/Taskonomy'
    cfg['dataset_dir'] = '/home/usr_name/data/Taskonomy'
    cfg['data_split_dir'] = cfg['dataset_dir']

    cfg['train_filenames'] = 'train_split.json'
    cfg['val_filenames'] = 'val_split.json'
    cfg['test_filenames'] = 'test_split.json'

    cfg['target_load_fn'] = load_ops.semantic_segment_label
    cfg['target_load_kwargs'] = {}

    cfg['normal_params'] = {'mean': [0.5, 0.5, 0.5], 'std': [0.5, 0.5, 0.5]}

    cfg['train_transform_fn'] = load_ops.Compose(cfg['task_name'], [
        load_ops.ToPILImage(),
        load_ops.Resize(list(cfg['input_dim'])),
        load_ops.RandomHorizontalFlip(0.5),
        load_ops.ColorJitter(brightness=0.2, contrast=0.2,
                             saturation=0.2, hue=0.1),
        load_ops.ToTensor(),
        load_ops.Normalize(**cfg['normal_params']),
    ])

    cfg['val_transform_fn'] = load_ops.Compose(cfg['task_name'], [
        load_ops.ToPILImage(),
        load_ops.Resize(list(cfg['input_dim'])),
        load_ops.ToTensor(),
        load_ops.Normalize(**cfg['normal_params']),
    ])

    cfg['test_transform_fn'] = load_ops.Compose(cfg['task_name'], [
        load_ops.ToPILImage(),
        load_ops.Resize(list(cfg['input_dim'])),
        load_ops.ToTensor(),
        load_ops.Normalize(**cfg['normal_params']),
    ])
    return cfg


def get_normal_configs():
    cfg = {}

    cfg['task_name'] = 'normal'

    cfg['input_dim'] = (128, 128)
    cfg['input_num_channels'] = 3

    cfg['target_dim'] = (128, 128)
    cfg['target_channel'] = 3

    # cfg['dataset_dir'] = '/your_path/data/Taskonomy'
    cfg['dataset_dir'] = '/home/usr_name/data/Taskonomy'
    cfg['data_split_dir'] = cfg['dataset_dir']

    cfg['train_filenames'] = 'train_split.json'
    cfg['val_filenames'] = 'val_split.json'
    cfg['test_filenames'] = 'test_split.json'

    cfg['target_load_fn'] = load_ops.load_raw_img_label
    cfg['target_load_kwargs'] = {}

    cfg['normal_params'] = {'mean': [0.5, 0.5, 0.5], 'std': [0.5, 0.5, 0.5]}

    cfg['train_transform_fn'] = load_ops.Compose(cfg['task_name'], [
        load_ops.ToPILImage(),
        load_ops.Resize(list(cfg['input_dim'])),
        # load_ops.RandomHorizontalFlip(0.5),
        # load_ops.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
        load_ops.ToTensor(),
        load_ops.Normalize(**cfg['normal_params']),
    ])

    cfg['val_transform_fn'] = load_ops.Compose(cfg['task_name'], [
        load_ops.ToPILImage(),
        load_ops.Resize(list(cfg['input_dim'])),
        load_ops.ToTensor(),
        load_ops.Normalize(**cfg['normal_params']),
    ])

    cfg['test_transform_fn'] = load_ops.Compose(cfg['task_name'], [
        load_ops.ToPILImage(),
        load_ops.Resize(list(cfg['input_dim'])),
        load_ops.ToTensor(),
        load_ops.Normalize(**cfg['normal_params']),
    ])
    return cfg


def get_room_layout_configs():
    cfg = {}

    cfg['task_name'] = 'room_layout'

    cfg['input_dim'] = (128, 128)
    cfg['input_num_channels'] = 3

    cfg['target_dim'] = 9

    # cfg['dataset_dir'] = '/your_path/data/Taskonomy'
    cfg['dataset_dir'] = '/home/usr_name/data/Taskonomy'
    cfg['data_split_dir'] = cfg['dataset_dir']

    cfg['train_filenames'] = 'train_split.json'
    cfg['val_filenames'] = 'val_split.json'
    cfg['test_filenames'] = 'test_split.json'

    cfg['target_load_fn'] = load_ops.point_info2room_layout
    # cfg['target_load_fn'] = load_ops.room_layout
    cfg['target_load_kwargs'] = {}

    cfg['normal_params'] = {'mean': [0.5224, 0.5222,
                                     0.5221], 'std': [0.2234, 0.2235, 0.2236]}

    cfg['train_transform_fn'] = load_ops.Compose(cfg['task_name'], [
        load_ops.ToPILImage(),
        load_ops.Resize(list(cfg['input_dim'])),
        # load_ops.RandomHorizontalFlip(0.5),
        load_ops.ColorJitter(brightness=0.2, contrast=0.2,
                             saturation=0.2, hue=0.1),
        load_ops.ToTensor(),
        load_ops.Normalize(**cfg['normal_params']),
    ])

    cfg['val_transform_fn'] = load_ops.Compose(cfg['task_name'], [
        load_ops.ToPILImage(),
        load_ops.Resize(list(cfg['input_dim'])),
        load_ops.ToTensor(),
        load_ops.Normalize(**cfg['normal_params']),
    ])

    cfg['test_transform_fn'] = load_ops.Compose(cfg['task_name'], [
        load_ops.ToPILImage(),
        load_ops.Resize(list(cfg['input_dim'])),
        load_ops.ToTensor(),
        load_ops.Normalize(**cfg['normal_params']),
    ])
    return cfg


class Cutout(object):
    def __init__(self, length, prob=1.0):
        self.length = length
        self.prob = prob

    def __call__(self, img):
        if np.random.binomial(1, self.prob):
            h, w = img.size(1), img.size(2)
            mask = np.ones((h, w), np.float32)
            y = np.random.randint(h)
            x = np.random.randint(w)

            y1 = np.clip(y - self.length // 2, 0, h)
            y2 = np.clip(y + self.length // 2, 0, h)
            x1 = np.clip(x - self.length // 2, 0, w)
            x2 = np.clip(x + self.length // 2, 0, w)

            mask[y1:y2, x1:x2] = 0.0
            mask = torch.from_numpy(mask)
            mask = mask.expand_as(img)
            img *= mask
        return img
