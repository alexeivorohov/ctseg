from dataclasses import dataclass, field, asdict

from typing import List, Dict, Any, Optional, TYPE_CHECKING

from torch.utils.data import DataLoader

import torch

import torchvision.transforms as transforms
import yaml


from .factory import (
    create_from_registry,
    MODEL_REGISTRY,
    LOSS_REGISTRY,
    DATASET_REGISTRY,
    AUGMENTATION_REGISTRY,
    OPTIMIZER_REGISTRY,
    SCHEDULER_REGISTRY,
    CALLBACK_REGISTRY,
)

if TYPE_CHECKING:
    from .models.base import MultiSegmBase


# --- Configuration Dataclasses ---


@dataclass
class ModelConfig:

    name: str

    params: Dict[str, Any] = field(default_factory=dict)

    def create(self, model_path: Optional[str] = None) -> "MultiSegmBase":
        """Instantiates a model from the registry and optionally loads a state dict."""

        model = create_from_registry(MODEL_REGISTRY, self.name, self.params)

        if model_path:

            state_dict = torch.load(model_path, map_location="cpu")

            if "state_dict" in state_dict:

                state_dict = state_dict["state_dict"]

            model.load_state_dict(state_dict)

        return model


@dataclass
class LoaderParams:

    batch_size: int
    num_workers: int
    shuffle: bool = True


@dataclass
class DatasetConfig:

    name: str
    split: str
    source: str
    params: Dict[str, Any] = field(default_factory=dict)
    loader: Optional[LoaderParams] = None

    def create(self, augmentation: Optional[Any] = None) -> Any:
        """Instantiates a dataset from the registry."""

        return create_from_registry(
            DATASET_REGISTRY,
            self.name,
            params=self.params,
            source=self.source,
            augmentation=augmentation,
        )


@dataclass
class AugmentationConfig:

    name: str
    params: Dict[str, Any] = field(default_factory=dict)

    def create(self) -> Any:
        """Instantiates a single augmentation from the registry."""

        return create_from_registry(AUGMENTATION_REGISTRY, self.name, self.params)


@dataclass
class OptimizerConfig:

    name: str
    params: Dict[str, Any] = field(default_factory=dict)

    def create(self, model_params: Any) -> torch.optim.Optimizer:
        """Instantiates an optimizer from the registry."""
        optimizer_cls = OPTIMIZER_REGISTRY.get(self.name)
        if optimizer_cls is None:
            raise ValueError(f"Unknown optimizer '{self.name}' in registry")
        return optimizer_cls(model_params, **self.params)


@dataclass
class SchedulerConfig:

    name: str
    params: Dict[str, Any] = field(default_factory=dict)

    def create(self, optimizer: torch.optim.Optimizer) -> Any:
        """Instantiates a scheduler from the registry."""

        return create_from_registry(
            SCHEDULER_REGISTRY, self.name, self.params, optimizer=optimizer
        )


@dataclass
class CallbackConfig:

    name: str
    params: Dict[str, Any] = field(default_factory=dict)

    def create(self, trial: Optional[Any] = None) -> Any:
        """Instantiates a single callback from the registry."""

        params = self.params.copy()

        if "pruning" in self.name.lower() and trial:

            params["trial"] = trial

        return create_from_registry(CALLBACK_REGISTRY, self.name, params)


@dataclass
class TrainerConfig:
    max_epochs: int
    accelerator: str = "auto"
    strategy: str = "auto"
    devices: Any = "auto"
    log_every_n_steps: int = 50
    precision: str = 'float32'
    accumulate_grad_batches: int = 1
    gradient_clip_val: float = 5.0
    min_epochs: int = 5

@dataclass
class MLFlowConfig:
    tracking_uri: str
    experiment_name: str

@dataclass
class ExperimentConfig:
    mlflow: MLFlowConfig
    model: ModelConfig
    datasets: List[DatasetConfig]
    trainer: TrainerConfig
    optimizer: OptimizerConfig
    scheduler: Optional[SchedulerConfig] = None
    augmentations: Optional[List[AugmentationConfig]] = None
    callbacks: Optional[List[CallbackConfig]] = None
    loss: str = 'Dice'
    loss_params: Dict[str, Any] = field(default_factory=dict)


# --- Helper ---

def configuration_reader(*args: str) -> Dict[str, Any]:
    """
    Reads one or more YAML configuration files and merges them.
    Subsequent files override keys from previous ones.
    """
    merged_config = {}
    for config_path in args:
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
            if config:
                merged_config.update(config)
    return merged_config

def load_config(*config_paths: str, cli_args: Dict[str, Any] = None) -> ExperimentConfig:
    """
    Loads configuration from one or more YAML files, merges them, 
    merges with CLI arguments, and returns a validated ExperimentConfig object.

    :param *config_paths: paths to configuration files
    :param cli_args: cli arguments passed to the call, will override existent

    """
    base_config = configuration_reader(*config_paths)
    if cli_args:
        # A simple merge, for nested dicts a deep merge would be better #TODO
        base_config.update(cli_args)
    
    # Manually instantiate dataclasses
    mlflow_config = MLFlowConfig(**base_config['mlflow'])
    model_config = ModelConfig(**base_config['model'])
    
    datasets_config = []
    for ds_conf in base_config.get('datasets', []):
        loader_params = LoaderParams(**ds_conf['loader']) if 'loader' in ds_conf else None
        datasets_config.append(DatasetConfig(
            name=ds_conf['name'],
            split=ds_conf['split'],
            source=ds_conf['source'],
            params=ds_conf.get('params', {}),
            loader=loader_params
        ))

    trainer_config = TrainerConfig(**base_config['trainer'])
    optimizer_config = OptimizerConfig(**base_config['optimizer'])
    
    scheduler_config = None
    if 'scheduler' in base_config and base_config['scheduler']:
        scheduler_config = SchedulerConfig(**base_config['scheduler'])
        
    augmentations_config = None
    if 'augmentations' in base_config and base_config['augmentations']:
        augmentations_config = [AugmentationConfig(**aug) for aug in base_config['augmentations']]
        
    callbacks_config = None
    if 'callbacks' in base_config and base_config['callbacks']:
        callbacks_config = [CallbackConfig(**cb) for cb in base_config['callbacks']]

    return ExperimentConfig(
        mlflow=mlflow_config,
        model=model_config,
        datasets=datasets_config,
        trainer=trainer_config,
        optimizer=optimizer_config,
        scheduler=scheduler_config,
        augmentations=augmentations_config,
        callbacks=callbacks_config,
        loss=base_config.get('loss', 'Dice'),
        loss_params=base_config.get('loss_params', {})
    )

def create_dataloaders(
    dataset_configs: List[DatasetConfig],
    augmentation_configs: Optional[List[AugmentationConfig]],
) -> (DataLoader, DataLoader):
    """Creates train and validation dataloaders using the dataset's built-in loader creation."""

    augmentation_pipeline = create_augmentations_pipeline(augmentation_configs)
    
    train_ds_config = next((ds for ds in dataset_configs if ds.split == 'train'), None)
    if train_ds_config is None:
        raise ValueError("Training dataset configuration must be specified.")

    # Create a single dataset instance using the training config
    dataset = train_ds_config.create(augmentation=augmentation_pipeline)
    
    train_loader_conf = train_ds_config.loader
    val_loader_conf = next((ds.loader for ds in dataset_configs if ds.split == 'val'), None)

    if not train_loader_conf or not val_loader_conf:
        raise ValueError("Loader parameters for both train and val splits must be configured.")
    
    # Assuming num_workers is consistent, pass it via kwargs to get_loaders
    # which will then pass it to the DataLoader constructor.
    num_workers = train_loader_conf.num_workers

    # Use the dataset's built-in method to get the loaders
    # This method will split the single dataset into train/val subsets.
    loaders = dataset.get_loaders(
        names=['train', 'val'],
        # Ratios are not in config, so we rely on the default [0.9, 0.1]
        shuffle=[train_loader_conf.shuffle, val_loader_conf.shuffle],
        batch_size=train_loader_conf.batch_size, # Assumes train and val batch sizes are the same
        num_workers=num_workers
    )

    if 'train' not in loaders or 'val' not in loaders:
        raise RuntimeError("Failed to create 'train' and 'val' dataloaders.")

    return loaders['train'], loaders['val']

def create_augmentations_pipeline(
    configs: Optional[List[AugmentationConfig]],
) -> Optional[transforms.Compose]:
    """Creates a composed augmentation pipeline from a list of configs."""

    if not configs:

        return None

    augmentations = [aug_conf.create() for aug_conf in configs]

    return transforms.Compose(augmentations)


def create_loss(name: str, params: Optional[Dict] = None) -> Any:
    """Instantiates a loss function from the registry."""

    return create_from_registry(LOSS_REGISTRY, name, params)


def create_callbacks_list(
    configs: List[CallbackConfig], trial: Optional[Any] = None
) -> List[Any]:
    """Instantiates callbacks from a list of configurations."""

    if not configs:

        return []

    return [cb_conf.create(trial=trial) for cb_conf in configs]