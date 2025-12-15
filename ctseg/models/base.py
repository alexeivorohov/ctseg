from abc import abstractmethod
from typing import Dict, Tuple, List, Any
import torch
import torch.nn as nn
import torch.optim as optim
import lightning as L
import torchmetrics

from ctseg.utils import OptConfigMixin
from ctseg.data_types import MultiTask
from ctseg.loss import UncertaintyWeightedLoss
from ctseg.modules.heads import RegressionHead, SegmentationHead, ClassificationHead
from ctseg.task import Task
from ctseg._globals_ import BASE_TASKS

# Accross all variations of this architecture there are following common parameters:
# - patch_size: int - size of the square patch
# - emb_dim: int - dimension of patch vectors after encoding
# - d_model: int - dimension of patch vectors after feature extraction


class MultiTaskBase(L.LightningModule, OptConfigMixin):
    """
    Abstract base class for multi-task learning models.

    This class provides a framework for building models that can perform multiple tasks simultaneously.
    It uses PyTorch Lightning for training and handles dynamic creation of task-specific heads,
    losses, and metrics.

    :param in_channels: Number of input channels for the image.
    :param patch_size: The size of the patches to be extracted from the input image.
    :param emb_dim: The dimension of the embedding for each patch.
    :param d_model: The dimension of the model's feature space. Defaults to `emb_dim` if None.
    :param lr: The learning rate for the optimizer.
    """
    def __init__(self, in_channels: int, patch_size: int, emb_dim: int, d_model: int = None, lr: float = 3e-5):
        super().__init__()
        self.tasks_dict = BASE_TASKS
        self.task_names = list(self.tasks_dict.keys()) # Useful to store
        self.lr = lr
        
        self.in_channels = in_channels
        self.patch_size = patch_size
        self.emb_dim = emb_dim

        if d_model is None: d_model = emb_dim
        self.d_model = d_model

        # 1. Setup losses and metrics from the final task registry
        self.task_losses = nn.ModuleDict({name: task.loss for name, task in self.tasks_dict.items()})
        self.task_metrics = torchmetrics.MetricCollection({name: task.metric for name, task in self.tasks_dict.items()})

        # 2. Define a map from task type to head class
        head_map = {
            'segmentation': SegmentationHead,
            'denoising': RegressionHead,
            'classification': ClassificationHead,
        }

        # 3. Dynamically create heads based on the tasks provided
        self.heads = nn.ModuleDict()
        for task_name, task_object in self.tasks_dict.items():
            task_type = task_object.type
            
            # Only create one head per *type* of task
            if task_type not in self.heads:
                print(f"Creating head for task type '{task_type}'...")
                head_class = head_map[task_type]
                
                # Link task parameters to the head
                head_params = self._get_head_params(task_object)
                self.heads[task_type] = head_class(**head_params)

    def _get_head_params(self, task: Task, **kwargs) -> Dict[str, Any]:
        """
        Gathers parameters for a head's constructor from a task object.

        :param task: The `Task` object to extract parameters from.
        :param kwargs: Additional keyword arguments to include in the parameters.
        :return: A dictionary of parameters for the head constructor.
        """
        params = {'d_model': self.d_model}
        params.update(kwargs)

        match task.type:
            case "segmentation":
                params['patch_size'] = self.patch_size
                # params['activation']
                if hasattr(task, "classes"):
                    params["classes"] = list(task.classes.values())
                else:
                    raise ValueError(f'Classification task {task} has no `classes` attribute')
            
            case "denoising":
                params['patch_size'] = self.patch_size
                params["out_channels"] = 1  # Assuming single-channel output
        
            case "classification":
                params["d_model"] = self.d_model
                params["num_classes"] = task.num_classes

        return params

    @abstractmethod
    def backbone_pass(self, img: torch.Tensor, tasks: List[str]=None) -> Dict[str, torch.Tensor]:
        """
        Processes image and extracts features.

        This method must be implemented by subclasses. It defines the core feature extraction
        network (the "backbone"). Optionally, different features can be passed to different heads.
        Heads will use extracted features for predictions.

        :param img: Batched input image tensor of shape [batch, channels, height, width].
        :param tasks: A list of task names indicating which tasks will be performed.
        :return: A dictionary where keys are task types and values are the corresponding
                 feature tensors, e.g., of shape [batch, patches_h, patches_w, d_model].
        """
        raise NotImplementedError("Subclasses must implement the backbone_pass method.")
    
    def forward(self, img: torch.Tensor, tasks: List[str]=None) -> Dict[str, torch.Tensor]:
        """
        Performs a forward pass through the model.

        It passes the input image through the backbone and then through the appropriate
        heads for the specified tasks.

        :param img: The input image tensor.
        :param tasks: A list of task names to perform. If None, all tasks are performed.
        :return: A dictionary of predictions, where keys are task names and values are the output tensors.
        """
        if tasks is None:
            tasks = self.task_names
        
        features_by_type = self.backbone_pass(img, tasks)
        outputs = {}
        for task_name in tasks:
            task_object = self.tasks_dict[task_name]
            task_type = task_object.type
            # A task object is mapped to a head via its type
            outputs[task_name] = self.heads[task_type](features_by_type[task_type])
        return outputs

    def _common_step(self, batch: MultiTask, stage: str) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Performs a common step for training and validation.

        Calculates losses and metrics for the given batch.

        :param batch: The input batch, an instance of `MultiTask` dataclass.
        :param stage: The current stage, e.g., 'train' or 'val'.
        :return: A tuple containing the total loss and a dictionary of predictions.
        """
        tasks = list(batch.tgt.keys())
        
        preds = self.forward(batch.src, tasks=tasks)
        
        task_losses_dict = {}
        
        for task_name in tasks:
            loss_func = self.task_losses[task_name]
            metric = self.task_metrics[task_name]
            
            task_pred = preds[task_name]
            task_target = batch.tgt[task_name]
            batch_size = task_pred.shape[0]

            loss = loss_func(task_pred, task_target)
            metric.update(task_pred, task_target)
            
            self.log(
                f"{stage}_{task_name}_metric", 
                metric, 
                on_step=False, 
                on_epoch=True, 
                logger=True,
                batch_size=batch_size,
                )
            
            self.log(
                f"{stage}_loss_{task_name}", 
                loss, 
                on_step=False, 
                on_epoch=True, 
                logger=True,
                batch_size=batch_size,
                )
            
            task_losses_dict[task_name] = loss

        if not task_losses_dict:
             return torch.tensor(0.0, device=self.device), preds
        
        # This part assumes a multi-loss wrapper exists, like UncertaintyWeightedLoss
        # If not, a simple sum can be used: total_loss = sum(task_losses_dict.values())
        if hasattr(self, 'multi_loss'):
            total_loss = self.multi_loss(task_losses_dict)
        else:
            total_loss = sum(task_losses_dict.values())

        self.log(
            f"{stage}_total_loss", 
            total_loss,  
            on_step=True, 
            on_epoch=True,
            prog_bar=True,
            logger=True,
            )
        
        return total_loss, preds

    def training_step(self, batch: MultiTask, batch_id: int) -> torch.Tensor:
        """
        PyTorch Lightning training step.

        :param batch: The batch of data.
        :param batch_id: The batch index.
        :return: The loss for the batch.
        """
        loss, _ = self._common_step(batch, 'train')
        return loss

    def validation_step(self, batch: MultiTask, batch_id: int):
        """
        PyTorch Lightning validation step.

        :param batch: The batch of data.
        :param batch_id: The batch index.
        :return: The loss for the batch.
        """
        loss, _ = self._common_step(batch, 'val')
        return loss

    def on_validation_epoch_end(self):
        """

        PyTorch Lightning hook called at the end of the validation epoch.
        Resets the metrics.
        
        """
        self.task_metrics.reset()

    def predict_step(self, batch: MultiTask, batch_id: int, dataloader_idx: int = 0) -> Dict[str, torch.Tensor]:
        """
        PyTorch Lightning prediction step.

        :param batch: The batch of data.
        :param batch_id: The batch index.
        :param dataloader_idx: The dataloader index.
        :return: A dictionary of predictions for all configured tasks.
        """
        # During prediction, run all tasks the model was configured with.
        tasks = list(self.tasks_dict.keys())
        return self.forward(batch.src, tasks=tasks)

    def configure_optimizers(self):
        """
        Configures the optimizers and learning rate schedulers.

        :return: The configured optimizers and schedulers.
        """
        if not hasattr(self, 'optimizer') or self.optimizer is None:
            self.optimizer = optim.Adam(self.parameters(), lr=self.lr)
        
        return self.fetch_optimizers()