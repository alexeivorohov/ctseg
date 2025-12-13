from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional, Any, Type, List, Dict, Tuple, Iterator

import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib.patches as mpatches

from ctseg._globals_ import SEGM_MASKS_ALL, SEGM_MASKS_ORDER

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
        if ax is None:
            fig, ax = plt.subplots(figsize=figsize)
            show_plt = True
        else:
            fig = ax.get_figure()
            show_plt = False

        sns.set_style("white")
        # Permute from (C, H, W) to (H, W, C) for displaying
        scan = self.scan.permute(1, 2, 0).detach().cpu()
        ax.imshow(scan.squeeze(), cmap='gray')

        if self.masks is not None:
            # Permute from (N, H, W) to (H, W, N) for processing
            masks = self.masks.permute(1, 2, 0)
            num_masks = masks.shape[-1]
            colors = sns.color_palette("hls", num_masks)
            
            legend_patches = []
            
            for i in range(num_masks):
                name = self.mask_names.get(i, "mask")
                mask_data = masks[..., i]
                mask_np = mask_data.cpu().numpy()

                # Create a colored overlay for each mask
                colored_mask = np.zeros((*mask_np.shape[:2], 4))
                colored_mask[mask_np.squeeze() > 0] = [*colors[i], alpha]
                ax.imshow(colored_mask)
                legend_patches.append(mpatches.Patch(color=colors[i], label=f'{i}:'+name))
            
            if legend_patches:
                ax.legend(handles=legend_patches)

        ax.set_title(f"Source: {self.source}, Scan ID: {self.scan_id}")
        ax.axis('off')
        
        if show_plt:
            plt.show()
            
        return fig, ax
    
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
