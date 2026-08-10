# dataset
import glob
import os

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from . import transforms


def sorted_list(path):
    tmplist = glob.glob(path)
    tmplist.sort()
    return tmplist


# ✅ NEW: HU CLAMP TRANSFORM
class ClampHU:
    def __init__(self, min_value=-1000, max_value=2000):
        self.min = min_value
        self.max = max_value

    def __call__(self, x):
        return np.clip(x, self.min, self.max)


class PDFDataset(Dataset):
    DEFAULT_DATA_ROOT = os.path.abspath(
        os.path.join(os.path.dirname(__file__), '..', 'mayo_dataset')
    )
    DOSE_LABELS = {
        '50%': 2,
        '25%': 4,
        '20%': 5,
        '10%': 10,
        '5%': 20,
    }
    BODY_PARTS = ('abdomen', 'lungs')
    _PAIR_CACHE = {}

    def __init__(self, phase, mode='mayo_local', data_root=None):
        train_transforms, val_transforms = self.get_transforms()

        if 'train' in phase:
            self.transforms = train_transforms
        else:
            self.transforms = val_transforms

        self.phase = phase
        self.mode = mode
        self.data_root = os.path.abspath(data_root or self.DEFAULT_DATA_ROOT)
        self.stride = 2

        self.debug_png_dir = os.path.join(self.data_root, 'pdf_png')
        self.debug_a_png_dir = os.path.join(self.debug_png_dir, 'A_png')
        self.debug_b_png_dir = os.path.join(self.debug_png_dir, 'B_png')
        os.makedirs(self.debug_a_png_dir, exist_ok=True)
        os.makedirs(self.debug_b_png_dir, exist_ok=True)

        self.sample_pairs = self._get_cached_pairs()
        self.q_path_list = [pair['ldct_path'] for pair in self.sample_pairs]
        self.A_size = len(self.q_path_list)

        self.dataset_size = [
            len([pair for pair in self.sample_pairs if pair['body_part'] == body_part])
            for body_part in self.BODY_PARTS
        ]

        print('dataset root:', self.data_root)
        print('number of images:', self.A_size)

    def _get_cached_pairs(self):
        cache_key = os.path.abspath(self.data_root)
        if cache_key not in self._PAIR_CACHE:
            self._PAIR_CACHE[cache_key] = self._collect_pairs()
        return self._PAIR_CACHE[cache_key]

    def _collect_pairs(self):
        sample_pairs = []

        for body_part in self.BODY_PARTS:
            body_root = os.path.join(self.data_root, body_part)
            if not os.path.isdir(body_root):
                continue

            patient_dirs = sorted(
                path for path in glob.glob(os.path.join(body_root, '*'))
                if os.path.isdir(path)
            )

            for patient_dir in patient_dirs:
                hdct_dir = os.path.join(patient_dir, 'HDCT_npy')
                if not os.path.isdir(hdct_dir):
                    continue

                for dose_dir in self.DOSE_LABELS:
                    ldct_dir = os.path.join(patient_dir, dose_dir)
                    if not os.path.isdir(ldct_dir):
                        continue

                    ldct_paths = sorted_list(os.path.join(ldct_dir, '*.npy'))[::self.stride]

                    for ldct_path in ldct_paths:
                        hdct_path = os.path.join(hdct_dir, os.path.basename(ldct_path))
                        if not os.path.isfile(hdct_path):
                            continue

                        sample_pairs.append({
                            'ldct_path': ldct_path,
                            'ndct_path': hdct_path,
                            'body_part': body_part,
                            'patient_id': os.path.basename(patient_dir),
                            'dose_dir': dose_dir,
                        })

        return sample_pairs

    def __getitem__(self, index):
        sample_pair = self.sample_pairs[index]
        q_path = sample_pair['ldct_path']
        f_path = sample_pair['ndct_path']

        # Load data
        q_data = np.load(q_path).astype(np.float32)
        f_data = np.load(f_path).astype(np.float32)

        # Ensure channel dimension
        if q_data.ndim == 2:
            q_data = q_data[None, ...]
        if f_data.ndim == 2:
            f_data = f_data[None, ...]

        # Apply transforms (includes clamp + normalize)
        if self.transforms is not None:
            q_data = self.transforms[0](q_data)
            f_data = self.transforms[1](f_data)

        dose = torch.FloatTensor([1.0 / self.define_label(q_path)])

        A = q_data  # low-dose
        B = f_data  # high-dose

        self._save_pair_pngs(A, B, sample_pair)

        return [B, A]

    def _to_vis_uint8(self, array):
        if torch.is_tensor(array):
            array = array.detach().cpu().numpy()

        array = np.asarray(array, dtype=np.float32)

        if array.ndim == 3 and array.shape[0] == 1:
            array = array[0]

        x_min = float(array.min())
        x_max = float(array.max())

        if abs(x_max - x_min) < 1e-6:
            return np.zeros_like(array, dtype=np.uint8)

        array = (array - x_min) / (x_max - x_min)
        return (array * 255).astype(np.uint8)

    def _debug_file_name(self, sample_pair, suffix):
        file_stem = os.path.splitext(os.path.basename(sample_pair['ndct_path']))[0]
        return '_'.join([
            str(self.phase),
            sample_pair['body_part'],
            sample_pair['patient_id'],
            sample_pair['dose_dir'],
            file_stem,
            suffix,
        ]) + '.png'

    def _save_pair_pngs(self, a_image, b_image, sample_pair):
        a_path = os.path.join(self.debug_a_png_dir, self._debug_file_name(sample_pair, 'A'))
        b_path = os.path.join(self.debug_b_png_dir, self._debug_file_name(sample_pair, 'B'))

        Image.fromarray(self._to_vis_uint8(a_image)).save(a_path)
        Image.fromarray(self._to_vis_uint8(b_image)).save(b_path)

    def get_sample_pair(self, index):
        return dict(self.sample_pairs[index])

    def load_raw_pair(self, index):
        sample_pair = self.sample_pairs[index]
        q_data = np.load(sample_pair['ldct_path']).astype(np.float32)
        f_data = np.load(sample_pair['ndct_path']).astype(np.float32)
        return f_data, q_data, dict(sample_pair)

    def load_name(self, index, sub_dir=False):
        sample_pair = self.sample_pairs[index]
        name = os.path.basename(sample_pair['ldct_path'])

        if sub_dir == 0:
            return name
        elif sub_dir == 1:
            return '_'.join([
                sample_pair['body_part'],
                sample_pair['patient_id'],
                sample_pair['dose_dir'],
                name,
            ])

    def get_pad_size(self, index):
        return (0, 0)

    def define_label(self, path):
        dose_dir = os.path.basename(os.path.dirname(path))

        if dose_dir in self.DOSE_LABELS:
            return self.DOSE_LABELS[dose_dir]
        if dose_dir == 'HDCT_npy':
            return 1

        raise ValueError(f'Unsupported dose directory for {path}')

    def __len__(self):
        return self.A_size

    def get_transforms(self):
        GLOBAL_RANDOM_STATE = np.random.RandomState(47)
        seed = GLOBAL_RANDOM_STATE.randint(10000000)

        RandomState1 = np.random.RandomState(seed)
        RandomState2 = np.random.RandomState(seed)

        # ✅ TRAIN TRANSFORMS (FIXED)
        train_raw_transformer = transforms.Compose([
            transforms.RandomFlip(RandomState1),
            transforms.RandomRotate90(RandomState1),

            # 🔥 MAIN FIX
            transforms.PercentileNormalizer(pmin=0, pmax=100),

            transforms.ToTensor(expand_dims=False)
        ])

        train_label_transformer = transforms.Compose([
            transforms.RandomFlip(RandomState2),
            transforms.RandomRotate90(RandomState2),

            # 🔥 KEEP SAME SCALE
            transforms.PercentileNormalizer(pmin=0, pmax=100),

            transforms.ToTensor(expand_dims=False)
        ])

        # ✅ VALIDATION TRANSFORMS
        val_raw_transformer = transforms.Compose([
            transforms.PercentileNormalizer(pmin=0, pmax=100),
            transforms.ToTensor(expand_dims=False)
        ])

        val_label_transformer = transforms.Compose([
            transforms.PercentileNormalizer(pmin=0, pmax=100),
            transforms.ToTensor(expand_dims=False)
        ])

        return [train_raw_transformer, train_label_transformer], \
            [val_raw_transformer, val_label_transformer]