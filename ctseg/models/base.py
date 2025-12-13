from abc import abstractmethod
from typing import Dict, Tuple, List
import torch
import torch.nn as nn
import torch.optim as optim
import lightning as L
import torchmetrics

from ctseg._globals_ import ALL_TASKS
from ctseg.utils import OptConfigMixin
from ctseg.data_types import BatchedScan
from ctseg.loss import UncertaintyWeightedLoss
from ctseg.modules.heads import RegressionHead, SegmentationHead, ClassificationHead

class MultiTaskBase(L.LightningModule, OptConfigMixin):
    def __init__(self, hidden_dim: int, patch_size: int):
        super().__init__()
        self.tasks_dict = ALL_TASKS
        
        # self.task_names = list(self.tasks_dict.keys())
        self.lr = 3e-5

        self.task_losses = nn.ModuleDict({name: task.loss for name, task in self.tasks_dict.items()})
        self.task_metrics = torchmetrics.MetricCollection({name: task.metric for name, task in self.tasks_dict.items()})
                
        self.heads = nn.ModuleDict({
            'segmentation': SegmentationHead(hidden_dim, ),
            'classification': ClassificationHead(),
            'denoising': RegressionHead()
        })

    @abstractmethod
    def backbone_pass(self, img: torch.Tensor) -> torch.Tensor:
        """
        Processes image and extracts features.

        Heads will use extracted features for predictions.

        :param img: batched input image
        :type img: torch.Tensor [batch, channels, height, width]
        :returns: image features/patches
        :rtype: torch.Tensor
        """
        raise NotImplementedError("Subclasses must implement the backbone_pass method.")
    
    def forward(self, img: torch.Tensor, tasks: List[str]) -> Dict[str, torch.Tensor]:
        features = self.backbone_pass(img)
        outputs = {}
        for task_name in tasks:
            task_object = self.tasks_dict[task_name]
            task_type = task_object.type
            if self.heads[task_type] is not None:
                outputs[task_name] = self.heads[task_type](features)
            else:
                # It means that this task type was not supported by the model
                pass
        return outputs

    def _common_step(self, batch: BatchedScan, stage: str) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        # Permute scans from (B, H, W, C) to (B, C, H, W) to match model expectations
        scans = batch.scans.permute(0, 3, 1, 2)

        # The tasks to perform are determined by the masks/targets available in the batch
        # In BatchedScan, mask_names is Dict[int, str]
        available_tasks = [name for name in batch.mask_names.values() if name in self.task_names]
        if not available_tasks:
            return torch.tensor(0.0, device=self.device), {}

        preds = self.forward(scans, tasks=available_tasks)
        
        task_losses_dict = {}
        
        # Create a reverse mapping from name to index
        mask_name_to_idx = {name: i for i, name in batch.mask_names.items()}
        
        # Permute masks from (B, H, W, N) to (B, N, H, W)
        if batch.masks.ndim == 4:
            permuted_masks = batch.masks.permute(0, 3, 1, 2)
        else: # Should not happen if collate is used
            permuted_masks = batch.masks

        for task_name in available_tasks:
            if task_name not in preds: continue

            loss_func = self.task_losses[task_name]
            metric = self.task_metrics[task_name]
            
            task_pred = preds[task_name]

            # Get the corresponding mask slice from the permuted tensor
            task_idx = mask_name_to_idx[task_name]
            task_target = permuted_masks[:, task_idx:task_idx+1, :, :] # Shape (B, 1, H, W)

            # Adjust target shape for different losses
            if isinstance(loss_func, nn.CrossEntropyLoss):
                task_target = task_target.squeeze(1) # [B, 1, H, W] -> [B, H, W]
            
            loss = loss_func(task_pred, task_target)
            metric.update(task_pred, task_target)
            
            self.log(f"{stage}_loss_{task_name}", loss, on_step=True, on_epoch=True, sync_dist=True)
            task_losses_dict[task_name] = loss

        if not task_losses_dict:
             return torch.tensor(0.0, device=self.device), preds

        total_loss = self.multi_loss(task_losses_dict)
        self.log(f"{stage}_total_loss", total_loss, on_step=True, on_epoch=True, sync_dist=True)
        
        return total_loss, preds

    def training_step(self, batch: BatchedScan, batch_id: int) -> torch.Tensor:
        loss, _ = self._common_step(batch, 'train')
        return loss

    def validation_step(self, batch: BatchedScan, batch_id: int):
        loss, _ = self._common_step(batch, 'val')
        # Visualization logic would need to be updated for multi-task
        return loss

    def on_validation_epoch_end(self):
        computed_metrics = self.task_metrics.compute()
        # The MetricCollection wraps results in a dict, e.g., {'binary_classification': tensor(...)}
        self.log_dict({f"val_{k}": v for k, v in computed_metrics.items()}, on_epoch=True)
        self.task_metrics.reset()

    def predict_step(self, batch: BatchedScan, batch_id: int, dataloader_idx: int = 0) -> Dict[str, torch.Tensor]:
        return self.forward(batch.scans, tasks=self.task_names)

    def configure_optimizers(self):
        if not hasattr(self, 'optimizer') or self.optimizer is None:
            self.optimizer = optim.Adam(self.parameters(), lr=self.lr)
        
        return self.fetch_optimizers()