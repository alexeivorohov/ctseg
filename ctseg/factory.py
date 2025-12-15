from typing import Dict, Type, Any, TYPE_CHECKING
import inspect
import torch.optim as optim
from torch.optim import lr_scheduler
from lightning.pytorch import callbacks as LCallbacks
import torchvision.transforms as transforms
import yaml
# from dacite import from_data, Config as DaciteConfig

if TYPE_CHECKING:
    from .models.base import MultiSegmBase
from . import models
from .loss import DiceLoss, DiceBCELoss, IoULoss
from .datasets import CTDataset, CTCropDataset
from .metric import IoU, Dice
from .callbacks import PredictionLogger

# --- Registries ---

MODEL_REGISTRY: Dict[str, Type['MultiSegmBase']] = {
    "AutoencViT": models.AutoencViT,
    "PatchAutoenc": models.PatchAutoenc,
}

LOSS_REGISTRY = {
    'Dice': DiceLoss,
    'DiceBCE': DiceBCELoss,
    'IoU': IoULoss,
}

METRIC_REGISTRY = {
    'IoU': IoU,
    'Dice': Dice,
}

OPTIMIZER_REGISTRY = {
    'Adam': optim.Adam,
    'AdamW': optim.AdamW,
    'RMSProp': optim.RMSprop,
}

def create_cosine_warmup_scheduler(optimizer, warmup_epochs: int, max_epochs: int, warmup_lr: float, max_lr: float, eta_min: float = 0.0):
    """
    Creates a sequential scheduler with a linear warmup phase followed by a cosine annealing phase.
    """
    warmup_scheduler = lr_scheduler.LinearLR(optimizer, start_factor=warmup_lr/max_lr, end_factor=1.0, total_iters=warmup_epochs)
    main_scheduler = lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs - warmup_epochs, eta_min=eta_min)
    return lr_scheduler.SequentialLR(optimizer, schedulers=[warmup_scheduler, main_scheduler], milestones=[warmup_epochs])

SCHEDULER_REGISTRY = {
    'ReduceLROnPlateau': lr_scheduler.ReduceLROnPlateau,
    'CosineAnnealingLR': lr_scheduler.CosineAnnealingLR,
    'CosineWithWarmup': create_cosine_warmup_scheduler,
}

CALLBACK_REGISTRY = {
    'EarlyStopping': LCallbacks.EarlyStopping,
    'SWA': LCallbacks.StochasticWeightAveraging,
    'PredictionLogger': PredictionLogger,
}

DATASET_REGISTRY = {
    'CTDataset': CTDataset,
    'CTCropDataset': CTCropDataset,
}

AUGMENTATION_REGISTRY = {
    'RandomHorizontalFlip': transforms.RandomHorizontalFlip,
    'RandomVerticalFlip': transforms.RandomVerticalFlip,
    'RandomRotation': transforms.RandomRotation,
    'ColorJitter': transforms.ColorJitter,
    'ElasticTransform': transforms.ElasticTransform,
}

# --- Helper ---

# import yaml
# from dacite import from_data, Config as DaciteConfig

# from .config import ExperimentConfig

# # --- Helper ---

# def configuration_reader(*args: str) -> Dict[str, Any]:
#     """
#     Reads one or more YAML configuration files and merges them.
#     Subsequent files override keys from previous ones.
#     """
#     merged_config = {}
#     for config_path in args:
#         with open(config_path, 'r') as f:
#             config = yaml.safe_load(f)
#             if config:
#                 merged_config.update(config)
#     return merged_config

# def load_config(config_path: str, cli_args: Dict = None) -> ExperimentConfig:
#     """
#     Loads configuration from a YAML file, merges with CLI arguments,
#     and returns a validated ExperimentConfig object.
#     """
#     base_config = configuration_reader(config_path)
#     if cli_args:
#         # A simple merge, for nested dicts a deep merge would be better
#         base_config.update(cli_args)
    
#     # Use dacite to load data into dataclasses
#     return from_data(
#         data_class=ExperimentConfig,
#         data=base_config,
#         config=DaciteConfig(strict=True)
    # )


def create_from_registry(registry: Dict[str, Type], name: str, params: Dict = None, **kwargs) -> Any:
    """
    Creates an instance from a registry, intelligently filtering kwargs.
    
    :param registry: Registry to create object from.
    :param name: Name of the class to search for in the registry.
    :param params: Dictionary of parameters to pass to the object's constructor.
    :param kwargs: Additional keyword arguments to pass to the constructor.
    :return: An instance of the specified class.
    """
    if name not in registry:
        raise ValueError(f"Unknown name: {name}. Available: {list(registry.keys())}")
    
    cls = registry[name]
    
    if params is None:
        params = {}

    # Combine params dict and kwargs, with kwargs taking precedence
    combined_params = {**params, **kwargs}

    try:
        sig = inspect.signature(cls.__init__)
        has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
        
        if has_varkw:
            # If __init__ accepts **kwargs, pass all params
            return cls(**combined_params)
        else:
            # Filter kwargs to match the constructor's signature
            valid_param_names = [p.name for p in sig.parameters.values()]
            filtered_params = {k: v for k, v in combined_params.items() if k in valid_param_names}
            return cls(**filtered_params)
    except Exception as e:
        raise RuntimeError(f"Failed to instantiate {name} from {registry.__name__ if hasattr(registry, '__name__') else 'registry'}") from e

import copy
from . import task as task_module
from ._globals_ import BASE_TASKS

def build_task_registry(task_config: dict) -> dict:
    """
    Initializes a task registry from base tasks and updates/extends it
    with a run-specific YAML configuration.
    """
    # Start with a deep copy of the base tasks to avoid side effects
    final_tasks = copy.deepcopy(BASE_TASKS)

    for name, config in task_config.items():
        if "class" not in config:
            raise ValueError(f"Task '{name}' in YAML config must specify a 'class'.")
            
        task_class_name = config["class"]
        task_class = getattr(task_module, task_class_name)
        params = config.get("params", {})

        if name in final_tasks:
            print(f"Updating task '{name}' with params: {params}")
        else:
            print(f"Adding new task '{name}' with params: {params}")

        # Create a new instance, effectively overriding or adding the task
        final_tasks[name] = task_class(**params)
        final_tasks[name].name = name # Ensure the name is consistent

    return final_tasks