import random

import numpy as np
import torch


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)


def seed_env_worker(seed):
    random.seed(seed)
    np.random.seed(seed)


def env_worker_seed(training_seed, worker_index):
    return int(training_seed) + int(worker_index)


def dataset_rng(seed):
    return random.Random(int(seed))


def baseline_rng(seed):
    return random.Random(int(seed))


def peek_python_rng():
    rng = random.Random()
    rng.setstate(random.getstate())
    return rng
