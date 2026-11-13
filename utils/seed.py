
import random

import numpy as np
import torch
from torch.utils.data import DataLoader


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def make_loader(ds, seed, shuffle):
    g = torch.Generator()
    g.manual_seed(seed)

    return DataLoader(
        ds,
        batch_size=32,
        num_workers=8,
        pin_memory=True,
        shuffle=shuffle,
        prefetch_factor=2,
        persistent_workers=True,
        worker_init_fn=seed_worker,
        generator=g
    )
