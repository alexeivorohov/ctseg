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
from .datasets import CTDataset
from .metric import IoU, Dice

# --- Registries ---

MODEL_REGISTRY: Dict[str, Type['MultiSegmBase']] = {
    "AutoencViT": models.AutoencViT,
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

SCHEDULER_REGISTRY = {
    'ReduceLROnPlateau': lr_scheduler.ReduceLROnPlateau,
}

CALLBACK_REGISTRY = {
    'EarlyStopping': LCallbacks.EarlyStopping,
    'SWA': LCallbacks.StochasticWeightAveraging
}

DATASET_REGISTRY = {
    'CTDataset': CTDataset,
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
            # Filter params to only those accepted by __init__
            valid_keys = {p.name for p in sig.parameters.values()}
            filtered_params = {k: v for k, v in combined_params.items() if k in valid_keys}
            return cls(**filtered_params)

    except (ValueError, TypeError):
        # Fallback for built-ins or other non-inspectable callables
        return cls(**combined_params)


