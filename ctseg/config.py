from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional, Tuple
from torch.utils.data import DataLoader, ConcatDataset
import dacite
import yaml
from ctseg.factory import (
    create_from_registry,
    MODEL_REGISTRY,
    DATASET_REGISTRY,
    AUGMENTATION_REGISTRY,
    OPTIMIZER_REGISTRY,
    SCHEDULER_REGISTRY,
    CALLBACK_REGISTRY,
)
from ctseg._globals_ import BASE_TASKS
from ctseg.task import Task
import torchvision.transforms as transforms

@dataclass
class ModelConfig:
    name: str
    params: Dict[str, Any] = field(default_factory=dict)

    def create(self, **kwargs) -> Any:
        return create_from_registry(MODEL_REGISTRY, self.name, {**self.params, **kwargs})

@dataclass
class DatasetConfig:
    name: str
    source: str
    split: str
    params: Dict[str, Any] = field(default_factory=dict)

    def create(self, **kwargs) -> Any:
        return create_from_registry(DATASET_REGISTRY, self.name, {**self.params, **kwargs, 'source': self.source, 'split': self.split})

@dataclass
class TaskConfig:
    name: str
    train_dataset: DatasetConfig
    val_dataset: DatasetConfig
    params: Dict[str, Any] = field(default_factory=dict)

@dataclass
class LoaderConfig:
    batch_size: int
    num_workers: int
    shuffle: bool = True

@dataclass
class AugmentationConfig:
    name: str
    params: Dict[str, Any] = field(default_factory=dict)

    def create(self) -> Any:
        return create_from_registry(AUGMENTATION_REGISTRY, self.name, self.params)

@dataclass
class OptimizerConfig:
    name: str
    params: Dict[str, Any] = field(default_factory=dict)

    def create(self, model_params: Any) -> Any:
        optimizer_cls = OPTIMIZER_REGISTRY.get(self.name)
        if optimizer_cls is None:
            raise ValueError(f"Unknown optimizer '{self.name}' in registry")
        return optimizer_cls(model_params, **self.params)

@dataclass
class SchedulerConfig:
    name: str
    params: Dict[str, Any] = field(default_factory=dict)

    def create(self, optimizer: Any) -> Any:
        return create_from_registry(SCHEDULER_REGISTRY, self.name, self.params, optimizer=optimizer)

@dataclass
class CallbackConfig:
    name: str
    params: Dict[str, Any] = field(default_factory=dict)

    def create(self, **kwargs) -> Any:
        return create_from_registry(CALLBACK_REGISTRY, self.name, {**self.params, **kwargs})

@dataclass
class TrainerConfig:
    epochs: int
    accelerator: str = "auto"
    strategy: str = "auto"
    devices: Any = "auto"
    precision: str = 'bf16-mixed'
    log_every_n_steps: int = 20
    gradient_clip_val: float = 5.0
    accumulate_grad_batches: int = 1

@dataclass
class MLFlowConfig:
    experiment_name: str
    tracking_uri: str = None

@dataclass
class Config:
    mlflow: MLFlowConfig
    model: ModelConfig
    tasks: List[Task]
    train_loader: LoaderConfig
    val_loader: LoaderConfig
    trainer: TrainerConfig
    optimizer: OptimizerConfig
    scheduler: Optional[SchedulerConfig] = None
    augmentations: Optional[List[AugmentationConfig]] = None
    callbacks: Optional[List[CallbackConfig]] = None

def create_tasks(task_configs: List[TaskConfig]) -> List[Task]:
    tasks = []
    for task_config in task_configs:
        task = BASE_TASKS[task_config.name]
        # Override default task parameters
        for key, value in task_config.params.items():
            setattr(task, key, value)
        # Attach dataset configs to the task object
        task.train_dataset_config = task_config.train_dataset
        task.val_dataset_config = task_config.val_dataset
        tasks.append(task)
    return tasks

def load_config(*config_paths: str) -> Config:
    merged_config = {}
    for path in config_paths:
        with open(path, 'r') as f:
            raw_config = yaml.safe_load(f)
            merged_config.update(raw_config)

    # Create tasks with overrides
    task_configs = [dacite.from_dict(data_class=TaskConfig, data=task_data) for task_data in merged_config.get('tasks', [])]
    tasks = create_tasks(task_configs)
    merged_config['tasks'] = tasks
    
    return dacite.from_dict(data_class=Config, data=merged_config)

def create_dataloaders(
    tasks: List[Task],
    train_loader_config: LoaderConfig,
    val_loader_config: LoaderConfig,
    augmentation_configs: Optional[List[AugmentationConfig]],
) -> Tuple[DataLoader, DataLoader]:
    
    augmentations = create_augmentations_pipeline(augmentation_configs)
    
    train_datasets = []
    val_datasets = []
    
    for task in tasks:
        train_datasets.append(task.train_dataset_config.create(augmentation=augmentations))
        val_datasets.append(task.val_dataset_config.create(augmentation=None)) # No augmentation for validation
        
    train_dataset = ConcatDataset(train_datasets)
    val_dataset = ConcatDataset(val_datasets)
    
    collate_fn = train_datasets[0].collate_fn if train_datasets else None
    
    train_loader = DataLoader(train_dataset, **vars(train_loader_config), collate_fn=collate_fn)
    val_loader = DataLoader(val_dataset, **vars(val_loader_config), collate_fn=collate_fn)
    
    return train_loader, val_loader

def create_augmentations_pipeline(
    configs: Optional[List[AugmentationConfig]],
) -> Optional[transforms.Compose]:
    if not configs:
        return None
    augmentations = [aug_conf.create() for aug_conf in configs]
    return transforms.Compose(augmentations)

def create_callbacks_list(
    configs: List[CallbackConfig], **kwargs
) -> List[Any]:
    if not configs:
        return []
    return [cb_conf.create(**kwargs) for cb_conf in configs]