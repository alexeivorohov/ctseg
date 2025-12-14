from typing import Protocol, runtime_checkable, Dict
import torch.nn as nn
import torchmetrics

from .loss import DiceLoss, IoULoss

# Using a protocol to define the interface of a task
@runtime_checkable
class Task(Protocol):
    type: str
    loss: nn.Module
    metric: torchmetrics.Metric

class MultiClassSegmentationTask:
    type = 'segmentation'
    def __init__(self, classes: Dict[int, str], loss_type: str = 'CrossEntropy', loss_params: dict = None):
        self.name = 'multi_class_segmentation'
        self.classes = classes
        self.num_classes = len(classes)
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

        self.metric = torchmetrics.JaccardIndex(task='multiclass', num_classes=self.num_classes)

    def __repr__(self):
        return f"MultiClassSegmentationTask(num_classes={self.num_classes})"

class DenoisingTask:
    type = 'denoising'
    def __init__(self):
        self.name = 'denoising'
        self.loss = nn.MSELoss()
        self.metric = torchmetrics.MeanSquaredError()

    def __repr__(self):
        return f"DenoisingTask(name='{self.name}')"

class ClassificationTask:
    type = 'classification'
    def __init__(self, name: str = 'binary_classification', num_classes: int = 1):
        self.name = name
        self.num_classes = num_classes
        if num_classes > 1:
            self.loss = nn.CrossEntropyLoss()
            self.metric = torchmetrics.AUROC(task='multiclass', num_classes=num_classes)
        else:
            self.loss = nn.BCEWithLogitsLoss()
            self.metric = torchmetrics.AUROC(task='binary')

    def __repr__(self):
        return f"ClassificationTask(name='{self.name}', num_classes={self.num_classes})"