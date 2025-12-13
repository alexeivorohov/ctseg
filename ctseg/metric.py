from typing import Dict, Tuple, List

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchmetrics import Metric

class IoU(Metric):
    '''
    Custom implementation of Intersection over Union metric.
    
    Designed for sigle-label segmentation tasks only.
    '''
    def __init__(self, smooth=1e-4, **kwargs):
        super().__init__(**kwargs)
        self.smooth = smooth
        self.add_state("intersection", default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.add_state("union", default=torch.tensor(0.0), dist_reduce_fx="sum")

    def _batch(self, preds: torch.Tensor, targets: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        '''
        Computes intersection and union values for batched images

        :param preds: predicted labels (probabilities)
        :type preds: torch.Tensor
        :param targets: target labels
        :type targets: torch.Tensor
        :return: labels intersection and union
        :rtype: Tuple[Tensor, Tensor]
        '''
        preds = preds.view(-1)
        targets = targets.view(-1)
        
        intersection = (preds * targets).sum()
        total = (preds + targets).sum()
        union = total - intersection
        
        return intersection, union

    def _metric(self, preds: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        intersection, union = self._batch(preds, targets)
        return (intersection + self.smooth) / (union + self.smooth)
    
    # required by Metric class
    def update(self, preds: torch.Tensor, targets: torch.Tensor):
        # preds, targets = self._input_format(preds, targets) # deprecated in torchmetrics?
        intersection, union = self._batch(preds, targets)
        self.intersection += intersection
        self.union += union
        
    # required by Metric class
    def compute(self) -> torch.Tensor:
        IoU = (self.intersection + self.smooth)/(self.union + self.smooth)
        return IoU

class Dice(Metric):

    def __init__(self, smooth=1e-4, **kwargs):
        super().__init__(**kwargs)
        self.smooth = smooth
        self.add_state("intersection", default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.add_state("total", default=torch.tensor(0.0), dist_reduce_fx="sum")

    def _batch(self, preds: torch.Tensor, targets: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:

        preds = preds.view(-1)
        targets = targets.view(-1)
        
        intersection = (preds * targets).sum()
        total = preds.sum() + targets.sum()
        
        return intersection, total

    def update(self, preds: torch.Tensor, targets: torch.Tensor):
        intersection, total = self._compute_batch(preds, targets)
        self.intersection += intersection
        self.total += total
        
    def compute(self) -> torch.Tensor:
        dice = (2.0*self.intersection + self.smooth)/(self.total + self.smooth)  
        return dice
    
    def compute_metric(self, preds: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        intersection, total = self._compute_batch(preds, targets)
        return (2.0 * intersection + self.smooth) / (total + self.smooth)

if __name__ == '__main__':
    
    pass