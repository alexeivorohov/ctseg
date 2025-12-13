from typing import Optional, Any, List, Dict, Tuple
import pathlib

import numpy as np
import torch
from torch.utils.data import Dataset
import h5py
import torchvision.transforms as transforms
from PIL import Image

from ._globals_ import SEGM_MASKS_ALL, DATA_PATH
from .data_types import CTScan, BatchedScan
from .utils import LazyLoadersMixin

class CTDataset(Dataset, LazyLoadersMixin):
    
    def __init__(
            self, 
            source: str, 
            augmentation: Optional[Any] = None, 
            split: str = None,
        ):
        
        self.mask_names = SEGM_MASKS_ALL

        source: pathlib.Path = DATA_PATH / source
        assert source.exists(), f'File {source.absolute()} does not exist'
        self.h5_path = source
        self.augmentation = augmentation
        
        self.h5_file = h5py.File(self.h5_path, 'r')
        
        self.indices = np.arange(self.h5_file['images'].shape[0])
        if split:
            if 'split' not in self.h5_file:
                raise ValueError(f"'split' column not found in {self.h5_path}")
            
            splits_from_file = self.h5_file['split'][:]
            self.indices = np.where(splits_from_file == split.encode('utf-8'))[0]
            
            if len(self.indices) == 0:
                available_splits = np.unique([s.decode('utf-8') for s in splits_from_file])
                print(f"Warning: No samples found for split '{split}'. Available splits: {available_splits}")

        self.images = self.h5_file['images']
        self.masks = self.h5_file['masks']
        self.sources = self.h5_file['source']
        self.scan_ids = self.h5_file['scan_id']
        self.collate_fn = BatchedScan.collate

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx: int) -> CTScan:
        real_idx = self.indices[idx]
        scan_np = self.images[real_idx, ...]
        masks_np = self.masks[real_idx, ...]
        
        scan_tensor = torch.from_numpy(scan_np).permute(2, 0, 1).float()
        
        masks_list = [torch.from_numpy(masks_np[..., i]).unsqueeze(0).float() for i in range(masks_np.shape[-1])]
        masks_tensor = torch.cat(masks_list, dim=0)

        if self.augmentation:
            # Separate color transformations from geometric/structural ones
            color_transforms = []
            other_transforms = []
            if isinstance(self.augmentation, transforms.Compose):
                for t in self.augmentation.transforms:
                    if isinstance(t, (transforms.ColorJitter, transforms.GaussianBlur, transforms.Grayscale)):
                        color_transforms.append(t)
                    else:
                        other_transforms.append(t)
            else: # Handle single transform case
                t = self.augmentation
                if isinstance(t, (transforms.ColorJitter, transforms.GaussianBlur, transforms.Grayscale)):
                    color_transforms.append(t)
                else:
                    other_transforms.append(t)

            # Apply geometric transforms to image and mask together
            if other_transforms:
                other_pipeline = transforms.Compose(other_transforms)
                stacked = torch.cat((scan_tensor, masks_tensor), dim=0)
                transformed_stacked = other_pipeline(stacked)
                scan_tensor, masks_tensor = torch.split(transformed_stacked, [scan_tensor.shape[0], masks_tensor.shape[0]], dim=0)

            # Apply color transforms only to the scan
            if color_transforms:
                color_pipeline = transforms.Compose(color_transforms)
                scan_tensor = color_pipeline(scan_tensor)

        masks_dict = {name: masks_tensor[i].unsqueeze(0) for i, name in enumerate(self.mask_names)}

        return CTScan(
            scan=scan_tensor,
            masks=masks_dict,
            source=self.sources[real_idx].decode('utf-8'),
            scan_id=self.scan_ids[real_idx],
            mask_names=self.mask_names
        )

    def get_scan(self, idx: int, as_tensor: bool = True) -> CTScan:
        """Fetches a single CTScan object by index without augmentation."""
        real_idx = self.indices[idx]
        scan_data = self.images[real_idx, ...]
        masks_data = self.masks[real_idx, ...]
        
        masks_dict = {name: masks_data[..., i] for i, name in enumerate(self.mask_names)}

        if as_tensor:
            scan_data = torch.from_numpy(scan_data).permute(2, 0, 1).float()
            masks_dict = {
                name: torch.from_numpy(mask).unsqueeze(0).float()
                for name, mask in masks_dict.items()
            }

        return CTScan(
            scan=scan_data,
            masks=masks_dict,
            source=self.sources[real_idx].decode('utf-8'),
            scan_id=self.scan_ids[real_idx],
            mask_names=self.mask_names
        )

    def __del__(self):
        if hasattr(self, 'h5_file') and self.h5_file:
            try:
                self.h5_file.close()
            except TypeError:
                pass
                
class CTCropDataset(CTDataset):
    # TODO: Implement random resized crop logic
    pass


class MultiClassCTDataset(CTDataset):
    def __init__(self, source: str, augmentation: Optional[Any] = None, split: str = None):
        # The mask_names are fixed for this dataset type, corresponding to the order of classes
        super().__init__(source=source, mask_names=SEGM_MASKS_ALL, augmentation=augmentation, split=split)
        # self.task_name = TASK.name

    def __getitem__(self, idx: int) -> CTScan:
        # Almost the same as parent, but we need to combine masks before augmentation
        # to ensure geometric augmentations are applied correctly to the combined mask.
        real_idx = self.indices[idx]
        scan_np = self.images[real_idx, ...]
        masks_np = self.masks[real_idx, ...] # Shape: [H, W, C]
        
        # Combine masks into a single multiclass mask
        # We take argmax along the channel dimension. Shape: [H, W]
        multiclass_mask_np = np.argmax(masks_np, axis=-1)

        scan_tensor = torch.from_numpy(scan_np).permute(2, 0, 1).float()
        # Add a channel dimension for augmentation compatibility. Shape: [1, H, W]
        mask_tensor = torch.from_numpy(multiclass_mask_np).unsqueeze(0).float()

        if self.augmentation:
            # We assume augmentations don't include color transforms for masks
            scan_tensor, mask_tensor = self._apply_augmentations(scan_tensor, mask_tensor)

        return CTScan(
            scan=scan_tensor,
            masks={self.task_name: mask_tensor.long()}, # Use .long() for CrossEntropyLoss
            source=self.sources[real_idx].decode('utf-8'),
            scan_id=self.scan_ids[real_idx],
            mask_names=[self.task_name]
        )

    def _apply_augmentations(self, scan_tensor, mask_tensor):
        # This logic is simplified from the parent. A more robust implementation
        # might be needed if complex, separate augmentations are used.
        # For now, we apply all augmentations to both scan and mask, which is
        # generally correct for geometric transforms.
        
        # We need to stack them for some transforms to work correctly
        stacked = torch.cat((scan_tensor, mask_tensor), dim=0)
        transformed_stacked = self.augmentation(stacked)
        scan_tensor, mask_tensor = torch.split(transformed_stacked, [scan_tensor.shape[0], mask_tensor.shape[0]], dim=0)

        return scan_tensor, mask_tensor

