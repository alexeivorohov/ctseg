from typing import Protocol, runtime_checkable, Dict
import torch.nn as nn
import torchmetrics

from .loss import DiceLoss, IoULoss

# Using a protocol to define the interface of a task
@runtime_checkable
class Task(Protocol):
    name: str
    loss: nn.Module
    metric: torchmetrics.Metric

class MultiClassSegmentationTask:
    def __init__(self, classes: Dict[int, str], loss_type: str = 'CrossEntropy', loss_params: dict = None):
        self.name = 'multi_class_segmentation'
        self.num_classes = classes
        if loss_params is None:
            loss_params = {}
        
        if loss_type == 'CrossEntropy':
            self.loss = nn.CrossEntropyLoss(**loss_params)
        elif loss_type == 'Dice':
            self.loss = DiceLoss(**loss_params)
        elif loss_type == 'IoU':
            self.loss = IoULoss(**loss_params)
        else:
            raise ValueError(f"Unsupported loss type for multiclass segmentation: {loss_type}")

        self.metric = torchmetrics.JaccardIndex(task='multiclass', num_classes=classes)

    def __repr__(self):
        return f"MultiClassSegmentationTask(num_classes={self.num_classes})"

class DenoisingTask:
    def __init__(self):
        self.name = 'denoising'
        self.loss = nn.MSELoss()
        self.metric = torchmetrics.MeanSquaredError()

    def __repr__(self):
        return f"DenoisingTask(name='{self.name}')"

class ClassificationTask:
    def __init__(self, name: str = 'binary_classification'):
        self.name = name
        self.loss = nn.BCEWithLogitsLoss()
        self.metric = torchmetrics.AUROC(task='binary')

    def __repr__(self):
        return f"ClassificationTask(name='{self.name}')"