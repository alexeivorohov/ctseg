from typing import Dict, Tuple, List

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchmetrics

from torch.nn.modules.loss import _Loss as Loss

#threshold?
def dice(preds: torch.Tensor, targets: torch.Tensor, eps: float=1e-3):
    
    assert preds.shape == targets.shape, f'Preds and targets dimension mismatch: {preds.shape} != {targets.shape}'
    
    intersection = (preds * targets).sum(dim=[1, 2, 3]) # Sum over C, H, W
    total = preds.sum(dim=[1, 2, 3]) + targets.sum(dim=[1, 2, 3]) # Sum over C, H, W

    # Compute dice for each image in the batch and average
    dice_per_batch = (2.0*intersection + eps)/(total + eps)  
    return dice_per_batch.mean()
    
def IoU(preds: torch.Tensor, targets: torch.Tensor, eps: float=1e-3):

    assert preds.shape == targets.shape
    
    intersection = (preds * targets).sum()
    total = (preds + targets).sum()
    union = total - intersection

    iou = (intersection + eps) / (union + eps)

    return iou
    
class DiceLoss(Loss):
    def __init__(self, eps: float = 1e-4):
        super().__init__()
        self.eps = eps

    def forward(self, preds: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:

        return 1 - dice(preds, targets)

class DiceBCELoss(DiceLoss):
    
    def __init__(self, eps: float = 1e-4):
        super(DiceBCELoss, self).__init__(eps)

    def forward(self, preds: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        
        _dice = dice(preds, targets, self.eps)
        BCE = F.binary_cross_entropy(preds, targets, reduction='mean')
        
        return BCE - _dice
    
class IoULoss(Loss):

    def __init__(self, eps: float = 1e-4):
        super(IoULoss, self).__init__()
        self.eps = eps
        
    def forward(self, preds: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:

        return 1 - IoU(preds, targets, self.eps)

class UncertaintyWeightedLoss(nn.Module):

    def __init__(self, tasks: List[str]):
        super().__init__()
        self.tasks = tasks
        # Create a learnable parameter for each task, initialized to 0.
        self.log_vars = nn.Parameter(torch.zeros(len(tasks)))

    def forward(self, task_losses: Dict[str, torch.Tensor]) -> torch.Tensor:
        
        total_loss = torch.tensor(0.0, device=self.log_vars.device)
        
        for i, task_name in enumerate(self.tasks):
            if task_name in task_losses:
                precision = torch.exp(-self.log_vars[i])
                total_loss += precision * task_losses[task_name] + self.log_vars[i]
        
        num_tasks = len(task_losses)
        if num_tasks > 1:
            total_loss /= num_tasks
            
        return total_loss

