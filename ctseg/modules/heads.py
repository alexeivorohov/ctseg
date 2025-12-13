from typing import Optional, Any, Type, List, Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

class MultiTaskDecoder(nn.Module):

    def __init__(
            self,
            tasks: List[str],
            d_model: int,
            nhead: int,
            mlp_expansion: float,
            num_layers: int,
            dropout: float,
            **kwargs
        ):
        '''
                

        :param tasks: Description
        :type tasks: List[str]
        :param d_model: Description
        :type d_model: int
        :param n_layers: Description
        :type n_layers: int
        :param num_heads: Description
        :type num_heads: int
        :param mlp_expansion: Description
        :type mlp_expansion: float
        :param kwargs: Description
        '''
        super().__init__(**kwargs)

        self.tasks = tasks
        self.queries = nn.ParameterDict(
            {task: nn.Parameter(torch.randn(1, 1, d_model)) for task in tasks}
        )

        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=int(d_model*mlp_expansion),
            dropout=dropout, activation=nn.SELU(), batch_first=True, norm_first=True,

        )
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers)

    def forward(
            self,
            seq: torch.Tensor,
            tasks: List[str],
            task_masks: Optional[Dict[str, torch.Tensor]] = None
        ) -> Dict[str, torch.Tensor]:
        '''
        

        :param seq: Input sequence
        :type seq: torch.Tensor [batch, len, d_model]
        :param tasks: Tasks for which to process sequence.
        :type tasks: List[str]
        :param task_masks: Task-specific attention masks
        :type task_masks: Dict[str, torch.Tensor]
        :returns: Sequence decoded with task-specific queries
        :rtype: Dict[str,  torch.Tensor [batch, len, d_model]
        '''
        batch, seq_len, _ = seq.shape

        outp = {}
        for i, task in enumerate(tasks):
            query_for_task = self.queries[task].expand(batch, seq_len, -1)
            query_mask = None
            if task_masks is not None:
                query_mask = task_masks.get(task, None)
            
            decoded_seq = self.decoder.forward(tgt=query_for_task, memory=seq, tgt_mask=query_mask)
            outp[task] = decoded_seq

        return outp
    
class RegressionHead(nn.Module):

    def __init__(self, d_model: int, out_channels: int, patch_size: int):
        super().__init__()
        # This is inspired by the decoder in DepthwiseSeparableAutoencoder
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(d_model, out_channels, kernel_size=1), # INFORMATON LOSS
            nn.ConvTranspose2d(out_channels, out_channels, kernel_size=patch_size, stride=patch_size, groups=out_channels),
            nn.ReLU(),
            nn.ConvTranspose2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(out_channels, out_channels, kernel_size=3, stride=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        '''
        Decodes image patches into image.
        
        :param x: Image patches
        :type x: torch.Tensor [batch, patches_h, patches_w, d_model]
        :return: Restored image
        :rtype: [batch, img_h, img_w, out_channels]
        '''
        return self.decoder(x)

class SegmentationHead(RegressionHead):
    def __init__(
            self, 
            in_channels: int, 
            classes: List[str], 
            patch_size: int, 
            activation = nn.Softmax(dim=-1)
        ):
        '''
        Docstring for __init__
        
        :param self: Description
        :param in_channels: Description
        :type in_channels: int
        :param classes: Description
        :type classes: List[str]
        :param patch_size: Description
        :type patch_size: int
        :param activation: Description
        '''
        super().__init__(in_channels, len(classes), patch_size)
        self.n_classes = len(classes)
        if self.n_classes and isinstance(activation, nn.Softmax):
            raise ValueError('Softmax activation can not be used in single class segmentation task')
        self.activation = activation
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        '''
        Predicts segmentation masks

        :param x: Image patches
        :type x: torch.Tensor [batch, patches_h, patches_w, d_model]
        :return: Restored image
        :rtype: [batch, img_h, img_w, len(classes)]
        '''
        
        x = self.decoder(x)
        return self.activation(x)

class ClassificationHead(nn.Module):
    def __init__(self, d_model, num_classes=1):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1, 1)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Linear(d_model // 2, num_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        '''
        Predicts image class

        :param x: Image patches
        :type x: torch.Tensor [batch, patches_h, patches_w, d_model]
        :return: logits
        :rtype: [batch, num_classes]
        '''
        x = x.permute(0, 3, 1, 2)
        pooled = self.pool.forward(x).squeeze()
        return F.log_softmax(self.mlp(pooled))
