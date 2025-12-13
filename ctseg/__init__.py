__version__ = "0.1.0"
import torch

# Prevents deadlocks when multiprocessing is used to load data from h5 files.
# Enforces effective and thread-safe strategy of spawning DataLoader process copies.
# Compatible only with Unix-based systems
torch.multiprocessing.set_start_method('forkserver')