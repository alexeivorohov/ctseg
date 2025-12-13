from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional, Any, Type, List, Dict, Tuple, Iterator

import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib.patches as mpatches

from ctseg._globals_ import SEGM_MASKS_ALL

@dataclass
class CTScan:
    scan: np.ndarray | torch.Tensor
    '''Shape: (H, W, C) or (C, H, W)'''
    source: str
    '''Source of the scan'''
    scan_id: int
    '''ID of the scan within the source'''
    mask_names: List[str] = field(default_factory=lambda: SEGM_MASKS_ALL)
    '''List of N mask names'''
    masks: Dict[str, np.ndarray | torch.Tensor | None] = \
        field(default_factory=lambda: {k: None for k in SEGM_MASKS_ALL})
    '''Shape: (H, W, N) or (N, H, W)'''
    attn_masks: Dict[str, torch.Tensor | None] = \
        field(default_factory=lambda: {k: None for k in SEGM_MASKS_ALL})
    '''Attention masks for excluding irrelevant regions and other training purposes'''

    def show(self, ax: Optional[plt.Axes] = None, figsize: Tuple[int, int] = (10, 10), alpha: float = 0.5):
        if ax is None:
            fig, ax = plt.subplots(figsize=figsize)
            show_plt = True
        else:
            fig = ax.get_figure()
            show_plt = False

        sns.set_style("white")
        
        scan_np = self.scan.cpu().numpy() if isinstance(self.scan, torch.Tensor) else self.scan
        if scan_np.shape[0] == 1: scan_np = scan_np.transpose(1, 2, 0)

        ax.imshow(scan_np.squeeze(), cmap='gray')
        
        # Filter out masks that are None
        valid_masks = {name: mask for name, mask in self.masks.items() if mask is not None}
        num_masks = len(valid_masks)
        colors = sns.color_palette("hls", num_masks)
        
        legend_patches = []
        
        for i, (name, mask_data) in enumerate(valid_masks.items()):
            mask_np = mask_data.cpu().numpy() if isinstance(mask_data, torch.Tensor) else mask_data
            if len(mask_np.shape) == 3 and mask_np.shape[0] == 1: mask_np = mask_np.transpose(1, 2, 0)

            # Create a colored overlay for each mask
            colored_mask = np.zeros((*mask_np.shape[:2], 4))
            colored_mask[mask_np.squeeze() > 0] = [*colors[i], alpha]
            ax.imshow(colored_mask)
            legend_patches.append(mpatches.Patch(color=colors[i], label=name))

        ax.set_title(f"Source: {self.source}, Scan ID: {self.scan_id}")
        ax.axis('off')
        if legend_patches:
            ax.legend(handles=legend_patches)
        
        if show_plt:
            plt.show()
            
        return fig, ax

@dataclass
class BatchedScan:
    scans: torch.Tensor
    '''Shape: (B, C, H, W)'''
    sources: List[str]
    '''List of B source strings'''
    scan_ids: List[int]
    '''List of B scan IDs'''
    masks: Dict[str, torch.Tensor]
    '''Dictionary of masks, each with shape (B, 1, H, W)'''
    mask_names: List[str] = field(default_factory=lambda: SEGM_MASKS_ALL)
    '''List of N mask names'''
    attn_masks: Dict[str, torch.Tensor | None] = \
        field(default_factory=lambda: {k: None for k in SEGM_MASKS_ALL})
    '''Attention masks for excluding irrelevant regions and other training purposes, each with shape (B, 1, H, W)'''
    
    def __len__(self):
        return self.scans.shape[0]

    def __getitem__(self, idx) -> CTScan:
        """Allows disassembly of the batch into individual CTScan instances."""
        # Create a dictionary of masks for the individual CTScan object
        individual_masks = {name: self.masks[name][idx] for name in self.mask_names}
        individual_attn_masks = {name: self.attn_masks[name][idx] if self.attn_masks.get(name) is not None else None for name in self.mask_names}
        
        return CTScan(
                scan=self.scans[idx],
                masks=individual_masks,
                source=self.sources[idx],
                scan_id=self.scan_ids[idx],
                mask_names=self.mask_names,
                attn_masks=individual_attn_masks
            )
    
    def to_list(self):
        return [self[i] for i in range(self.__len__())]

    @classmethod
    def collate(cls, batch: List[CTScan]) -> BatchedScan:
        """
        Custom collate function to be used by a DataLoader.
        Takes a list of CTScan objects and creates a single BatchedScan instance.
        """
        scans = torch.stack([item.scan for item in batch], dim=0)
        
        mask_names = batch[0].mask_names
        batched_masks = {}
        for name in mask_names:
             batched_masks[name] = torch.stack([item.masks[name] for item in batch], dim=0)

        # Batch attention masks if they exist
        batched_attn_masks = {}
        if batch[0].attn_masks and any(batch[0].attn_masks.values()):
             for name in mask_names:
                batched_attn_masks[name] = torch.stack([item.attn_masks[name] for item in batch], dim=0)
        else:
            batched_attn_masks = {k: None for k in SEGM_MASKS_ALL}


        sources = [item.source for item in batch]
        scan_ids = [item.scan_id for item in batch]
        
        return BatchedScan(
            scans=scans,
            masks=batched_masks,
            sources=sources,
            scan_ids=scan_ids,
            mask_names=mask_names,
            attn_masks=batched_attn_masks
        )
