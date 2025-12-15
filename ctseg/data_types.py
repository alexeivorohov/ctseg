from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional, Any, Type, List, Dict, Tuple, Iterator

import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib.patches as mpatches

from ctseg._globals_ import SEGM_MASKS_ALL, SEGM_MASKS_ORDER


def plot_ct_scan(
    scan: torch.Tensor,
    masks: Optional[torch.Tensor] = None,
    source: str = "N/A",
    scan_id: int = -1,
    mask_names: Dict[int, str] = None,
    ax: Optional[plt.Axes] = None,
    figsize: Tuple[int, int] = (10, 10),
    alpha: float = 0.5,
    title_prefix: str = ""
):
    """
    Plots a CT scan and its corresponding masks.

    Args:
        scan (torch.Tensor): The scan tensor of shape (C, H, W).
        masks (Optional[torch.Tensor]): The masks tensor of shape (N, H, W).
        source (str): The source of the scan.
        scan_id (int): The ID of the scan.
        mask_names (Dict[int, str]): Names for the masks.
        ax (Optional[plt.Axes]): Matplotlib axes to plot on. If None, a new figure is created.
        figsize (Tuple[int, int]): Size of the figure if a new one is created.
        alpha (float): Transparency of the mask overlay.
        title_prefix (str): A prefix for the plot title.
    """
    if mask_names is None:
        mask_names = SEGM_MASKS_ORDER

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
        show_plt = True
    else:
        fig = ax.get_figure()
        show_plt = False

    sns.set_style("white")
    # Permute from (C, H, W) to (H, W, C) for displaying
    scan_display = scan.permute(1, 2, 0).detach().cpu()
    ax.imshow(scan_display.squeeze(), cmap='gray')

    if masks is not None:
        # Permute from (N, H, W) to (H, W, N) for processing
        masks_display = masks.permute(1, 2, 0)
        num_masks = masks_display.shape[-1]
        colors = sns.color_palette("hls", num_masks)

        legend_patches = []

        for i in range(num_masks):
            name = mask_names.get(i, "mask")
            mask_data = masks_display[..., i]
            
            # Check if mask has any positive values before plotting
            if torch.any(mask_data > 0):
                mask_np = mask_data.cpu().numpy()

                # Create a colored overlay for each mask
                colored_mask = np.zeros((*mask_np.shape[:2], 4))
                colored_mask[mask_np.squeeze() > 0] = [*colors[i], alpha]
                ax.imshow(colored_mask)
                legend_patches.append(mpatches.Patch(color=colors[i], label=f'{i}:{name}'))

        if legend_patches:
            ax.legend(handles=legend_patches)

    ax.set_title(f"{title_prefix}Source: {source}, Scan ID: {scan_id}")
    ax.axis('off')

    if show_plt:
        plt.show()

    return fig, ax

# TODO: fix channels
# TODO: get rid of numpy?
@dataclass
class CTScan:
    scan: torch.Tensor
    '''Shape: (C, H, W)'''
    source: str
    '''Source of the scan'''
    scan_id: int
    '''ID of the scan within the source'''
    masks: Optional[torch.Tensor] = field(default=None)
    '''Stacked masks tensor shape: (N, H, W)'''
    attn_masks: Optional[torch.Tensor] = field(default=None)
    '''Attention masks for excluding irrelevant regions and other
    purposes, must have shape (H, W) or (H, W, N)'''
    mask_names: Dict[int, str] = field(default_factory=lambda: SEGM_MASKS_ORDER)
    '''Dict with N mask names, keys are their positions in stacked mask tensor'''

    def show(self, ax: Optional[plt.Axes] = None, figsize: Tuple[int, int] = (10, 10), alpha: float = 0.5):
        return plot_ct_scan(
            scan=self.scan,
            masks=self.masks,
            source=self.source,
            scan_id=self.scan_id,
            mask_names=self.mask_names,
            ax=ax,
            figsize=figsize,
            alpha=alpha
        )
    
# TODO: add load method for faster loading from file

@dataclass
class BatchedScan:
    scans: torch.Tensor
    '''Shape: (B, C, H, W)'''
    sources: List[str]
    '''List of B source strings'''
    scan_ids: List[int]
    '''List of B scan IDs'''
    masks: torch.Tensor
    '''Stacked masks tensor (B, N, H, W)'''
    attn_masks: Optional[torch.Tensor] = field(default=None)
    '''Attention masks for excluding irrelevant regions and other
    purposes, must have shape (B, H, W) or (B, N, H, W)'''
    mask_names: Dict[int, str] = field(default_factory=lambda: SEGM_MASKS_ORDER)
    '''Dict with N mask names, keys are their positions in stacked mask tensor'''
    
    def __len__(self):
        return self.scans.shape[0]

    def __getitem__(self, idx: int) -> CTScan:
        '''
        Get individual CTScan from batch.
        '''
        attn_mask = None 
        if self.attn_masks is not None:
            attn_mask = self.attn_masks[idx, ...]
        
        return CTScan(
                scan=self.scans[idx, ...], # Already (C, H, W)
                masks=self.masks[idx, ...], # Already (N, H, W)
                source=self.sources[idx],
                scan_id=self.scan_ids[idx],
                mask_names=self.mask_names,
                attn_masks=attn_mask,
            )
    
    def to_list(self):
        return [self[i] for i in range(self.__len__())]

    @classmethod
    def collate(cls, batch: List[CTScan]) -> BatchedScan:
        """
        Custom collate function to be used by a DataLoader.
        Takes a list of CTScan objects (with channels-first tensors)
        and creates a single BatchedScan instance.
        """
        # Input tensors are already (C, H, W), so stacking creates (B, C, H, W)
        scans = torch.stack([item.scan for item in batch], dim=0)
        sources = [item.source for item in batch]
        scan_ids = [item.scan_id for item in batch]
        mask_names = batch[0].mask_names

        # Handle masks
        masks = [item.masks for item in batch]
        has_masks = [m is not None for m in masks]

        if all(has_masks):
            # Input masks are (N, H, W), stacking gives (B, N, H, W)
            batched_masks = torch.stack(masks, dim=0)
        elif not any(has_masks):
            b, c, h, w = scans.shape
            n = len(mask_names)
            batched_masks = torch.zeros(b, n, h, w, dtype=scans.dtype, device=scans.device)
        else:
            first_mask = next(m for m in masks if m is not None)
            filled_masks = [m if m is not None else torch.zeros_like(first_mask) for m in masks]
            batched_masks = torch.stack(filled_masks, dim=0)

        # Handle attention masks
        attn_masks = [item.attn_masks for item in batch]
        has_attn_masks = [m is not None for m in attn_masks]
        batched_attn_masks = None

        if all(has_attn_masks):
            batched_attn_masks = torch.stack(attn_masks, dim=0)
        elif any(has_attn_masks):
            first_attn_mask = next(m for m in attn_masks if m is not None)
            filled_attn_masks = [m if m is not None else torch.zeros_like(first_attn_mask) for m in attn_masks]
            batched_attn_masks = torch.stack(filled_attn_masks, dim=0)
        
        return BatchedScan(
            scans=scans,
            masks=batched_masks,
            sources=sources,
            scan_ids=scan_ids,
            mask_names=mask_names,
            attn_masks=batched_attn_masks
        )

@dataclass
class MultiTask:
    """
    Handles seamless passing of different datasets and tasks through the model.
    Each instance can be seen as a mini-batch for one or more tasks.
    """
    src: torch.Tensor
    """Input data, typically a tensor of shape (B, C, H, W) for a batch of images."""

    tgt: Dict[str, torch.Tensor]
    """A dictionary where keys are task names and values are the corresponding target tensors."""

    task_mapping: Dict[str, torch.Tensor]
    """
    Logical masks or indices for the batch dimension, mapping extracted features to relevant heads.
    For each task, it specifies which items in the batch belong to it.
    """
    origin: List[str]
    """List of strings which indicate origin of the data"""
    scan_ids: List[int]
    """List of B scan IDs"""

    masks: Optional[torch.Tensor] = None
    """Optional padding mask, if required."""

    def to(self, device: torch.device) -> MultiTask:
        """Moves all tensor attributes to the specified device."""
        self.src = self.src.to(device)
        self.tgt = {name: tensor.to(device) for name, tensor in self.tgt.items()}
        self.task_mapping = {name: tensor.to(device) for name, tensor in self.task_mapping.items()}
        if self.masks is not None:
            self.masks = self.masks.to(device)
        return self

    @classmethod
    def collate_fn(cls, tasks: List['MultiTask']) -> 'MultiTask':
        """
        Collates a list of MultiTask objects by concatenating them along the batch dimension.
        """
        if not tasks:
            raise ValueError("Cannot collate an empty list of tasks.")

        # 1. Concatenate sources
        sources = torch.cat([task.src for task in tasks], dim=0)

        # 2. Handle targets and task_mapping
        all_task_names = set(key for task in tasks for key in task.tgt.keys())

        collated_targets: Dict[str, List[torch.Tensor]] = {name: [] for name in all_task_names}
        collated_mappings: Dict[str, List[torch.Tensor]] = {name: [] for name in all_task_names}

        current_pos = 0
        for task in tasks:
            batch_size = task.src.shape[0]
            for task_name in task.tgt.keys():
                collated_targets[task_name].append(task.tgt[task_name])
                # Offset the indices in task_mapping
                collated_mappings[task_name].append(task.task_mapping[task_name] + current_pos)
            current_pos += batch_size

        final_targets = {
            name: torch.cat(tensors, dim=0)
            for name, tensors in collated_targets.items() if tensors
        }
        
        task_mapping = {
            name: torch.cat(tensors, dim=0)
            for name, tensors in collated_mappings.items() if tensors
        }

        # 3. Handle metadata
        origin = [s for task in tasks for s in task.origin]
        scan_ids_list = [sid for task in tasks for sid in task.scan_ids]

        # 4. Handle masks
        collated_masks = None
        has_masks = [task.masks is not None for task in tasks]

        if all(has_masks):
            collated_masks = torch.cat([task.masks for task in tasks], dim=0)
        elif any(has_masks):
            raise ValueError("When using masks with MultiTask, all collated items must have a 'masks' tensor.")

        return cls(
            src=sources,
            tgt=final_targets,
            task_mapping=task_mapping,
            origin=origin,
            scan_ids=scan_ids_list,
            masks=collated_masks
        )
