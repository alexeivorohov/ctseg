from typing import Optional, Any, List, Dict, Tuple
import pathlib
import logging

import numpy as np
import torch
from torch.utils.data import Dataset
import h5py
import torchvision.transforms as transforms
from PIL import Image

from ._globals_ import SEGM_MASKS_ALL, DATA_PATH, SEGM_MASKS_ORDER
from .data_types import CTScan, MultiTask
from .utils import LazyLoadersMixin

class CTDataset(Dataset, LazyLoadersMixin):
    """PyTorch Dataset for loading CT scans and masks from an HDF5 file.
    This dataset is designed to work with HDF5 files containing 'images', 'masks',
    and other metadata. It supports splitting data into subsets (e.g., train, val)
    and applying data augmentations.

    To support multiprocessing in DataLoader, it handles pickling and unpickling
    of the dataset object, ensuring that the HDF5 file is re-opened in each worker process.
    Example: https://discuss.pytorch.org/t/hdf5-multi-threaded-alternative/6189/2
    """
    
    def __init__(
            self,
            source: str,
            augmentations: Optional[Dict[str, List[callable]]] = None,
            split: str = None,
            task_name: str = 'segmentation',
        ):
        """
        :param source: Name of the HDF5 file in the data directory.
        :type source: str
        :param augmentations: A dictionary with 'structural' and 'channel' keys,
            containing lists of augmentation callables. Structural augmentations
            are applied to both scans and masks, while channel augmentations
            are applied only to scans.
        :type augmentations: Optional[Dict[str, List[callable]]]
        :param split: The name of the data split to use (e.g., 'train', 'val', 'test').
            If None, all data is used.
        :type split: str
        :param task_name: The name for the task, used to structure the output `MultiTask` object.
        :type task_name: str
        """
        
        self.mask_names = SEGM_MASKS_ORDER
        self.task_name = task_name

        source_path: pathlib.Path = DATA_PATH / source
        assert source_path.exists(), f'File {source_path.absolute()} does not exist'
        self.h5_path = source_path
        
        self.struct_augmentations = None
        self.channel_augmentations = None
        if augmentations:
            self.set_augmentations(
                structural=augmentations.get('structural', []),
                channel=augmentations.get('channel', [])
            )
        
        self.h5_file = h5py.File(self.h5_path, 'r')
        
        self.indices = np.arange(self.h5_file['images'].shape[0])
        if split:
            if 'split' not in self.h5_file:
                raise ValueError(f"'split' column not found in {self.h5_path}")
            
            splits_from_file = self.h5_file['split'][:]
            self.indices = np.where(splits_from_file == split.encode('utf-8'))[0]
            
            if len(self.indices) == 0:
                available_splits = np.unique([s.decode('utf-8') for s in splits_from_file])
                logging.warning(f"No samples found for split '{split}'. Available splits: {available_splits}")

        self.images = self.h5_file['images']
        self.masks = self.h5_file['masks']
        self.sources = self.h5_file['source']
        self.scan_ids = self.h5_file['scan_id']
        self.collate_fn = MultiTask.collate_fn

    def __getstate__(self):
        """Return state for pickling, excluding the unpickleable HDF5 file handle."""
        state = self.__dict__.copy()
        state['h5_file'] = None
        state['images'] = None
        state['masks'] = None
        state['sources'] = None
        state['scan_ids'] = None
        return state

    def __setstate__(self, state):
        """Restore state from pickling, re-opening the HDF5 file."""
        self.__dict__.update(state)
        self.h5_file = h5py.File(self.h5_path, 'r')
        self.images = self.h5_file['images']
        self.masks = self.h5_file['masks']
        self.sources = self.h5_file['source']
        self.scan_ids = self.h5_file['scan_id']

    def __len__(self):
        """Returns the number of samples in the dataset."""
        return len(self.indices)

    def __getitem__(self, idx: int) -> MultiTask:
        """
        Retrieves a sample from the dataset at the specified index.
        :param idx: The index of the sample to retrieve.
        :type idx: int
        :return: A MultiTask object containing the scan and masks as a mini-batch of size 1.
        :rtype: MultiTask
        """
        real_idx = self.indices[idx]
        scan_np = self.images[real_idx, ...]
        masks_np = self.masks[real_idx, ...]
        
        # to torch tensor, shape (C, H, W) for scan and (N, H, W) for masks for augmentation
        scan_tensor = torch.from_numpy(scan_np).permute(2, 0, 1).float()
        masks_tensor = torch.from_numpy(masks_np).permute(2, 0, 1).float()

        if self.struct_augmentations or self.channel_augmentations:
            scan_tensor, masks_tensor = self._augmentation(scan_tensor, masks_tensor)
        
        return MultiTask(
            src=scan_tensor.unsqueeze(0),
            tgt={self.task_name: masks_tensor.unsqueeze(0)},
            task_mapping={self.task_name: torch.tensor([0], dtype=torch.long)},
            origin=[self.sources[real_idx].decode('utf-8')],
            scan_ids=[self.scan_ids[real_idx]]
        )
    
    def set_augmentations(
            self, 
            structural: List[callable],
            channel: List[callable],
            ):
        """Initialises structural and channel augmentation pipelines.
        
        :param structural: List of augmentations to be applied to both scan and masks.
        :type structural: List[callable]
        :param channel: List of augmentations to be applied to scan only.
        :type channel: List[callable]
        """
        if structural:
            self.struct_augmentations = transforms.Compose(structural)
        if channel:
            self.channel_augmentations = transforms.Compose(channel)

    def _augmentation(self, scan_tensor: torch.Tensor, masks_tensor: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Applies augmentations to a scan and its corresponding masks.
        :param scan_tensor: The input scan tensor with shape (C, H, W).
        :type scan_tensor: torch.Tensor
        :param masks_tensor: The input masks tensor with shape (N, H, W).
        :type masks_tensor: torch.Tensor
        :return: A tuple containing the augmented scan and masks tensors.
        :rtype: Tuple[torch.Tensor, torch.Tensor]
        """

        if self.struct_augmentations:
            # stack scan and masks, assumes channel-first (C, H, W)
            stacked = torch.cat((scan_tensor, masks_tensor), dim=0)
            transformed_stacked = self.struct_augmentations(stacked)
            scan_tensor, masks_tensor = torch.split(transformed_stacked, [scan_tensor.shape[0], masks_tensor.shape[0]], dim=0)

        if self.channel_augmentations:
            scan_tensor = self.channel_augmentations(scan_tensor)
            
        return scan_tensor, masks_tensor

    def get_scan(self, idx: int, augmented: bool = False) -> CTScan:
        """
        Fetches a single CTScan object by index.
        :param idx: The index of the scan to fetch.
        :type idx: int
        :param augmented: If True, applies augmentations if they are defined. Defaults to False.
        :type augmented: bool
        :return: A CTScan object.
        :rtype: CTScan
        """
        real_idx = self.indices[idx]
        scan_np = self.images[real_idx, ...]
        masks_np = self.masks[real_idx, ...]
        
        # to torch tensor, shape (C, H, W) for scan and (N, H, W) for masks for augmentation
        scan_tensor = torch.from_numpy(scan_np).permute(2, 0, 1).float()
        masks_tensor = torch.from_numpy(masks_np).permute(2, 0, 1).float()

        if augmented and (self.struct_augmentations or self.channel_augmentations):
            scan_tensor, masks_tensor = self._augmentation(scan_tensor, masks_tensor)
        
        
        return CTScan(
            scan=scan_tensor,
            masks=masks_tensor,
            source=self.sources[real_idx].decode('utf-8'),
            scan_id=self.scan_ids[real_idx],
            mask_names=self.mask_names
        )

    def __del__(self):
        """Closes the HDF5 file handle when the object is deleted."""
        if hasattr(self, 'h5_file') and self.h5_file:
            self.h5_file.close()
                
class CTCropDataset(CTDataset):
    """
    A dataset that extracts multiple smaller, deterministically-placed patches 
    from each original CT scan.
    
    This dataset increases the total number of samples by a factor of the number
    of crop positions (5). It avoids taking patches from the corners, instead
    using the center and the center of each edge.
    """
    def __init__(
        self,
        *args: Any,
        crop_fraction: int = 4,
        **kwargs: Any,
    ):
        """
        :param crop_fraction: The fraction of the original side length to use for the square crop.
            For example, 4 means a crop of size (H/4, W/4). Defaults to 4.
        :type crop_fraction: int
        :param args: Positional arguments for the parent CTDataset constructor.
        :param kwargs: Keyword arguments for the parent CTDataset constructor.
        """
        super().__init__(*args, **kwargs)
        self.crop_fraction = crop_fraction
        
        # Get original image dimensions from the HDF5 dataset shape
        H, W = self.images.shape[1:3]
        
        crop_h = H // self.crop_fraction
        crop_w = W // self.crop_fraction
        
        # TODO: Create a better algorithm for position generation
        # Define the 5 non-corner positions for cropping
        self.crop_params = []
        # Center
        self.crop_params.append({'y': (H - crop_h) // 2, 'x': (W - crop_w) // 2, 'h': crop_h, 'w': crop_w})
        # Top-Center
        self.crop_params.append({'y': 0, 'x': (W - crop_w) // 2, 'h': crop_h, 'w': crop_w})
        # Bottom-Center
        self.crop_params.append({'y': H - crop_h, 'x': (W - crop_w) // 2, 'h': crop_h, 'w': crop_w})
        # Center-Left
        self.crop_params.append({'y': (H - crop_h) // 2, 'x': 0, 'h': crop_h, 'w': crop_w})
        # Center-Right
        self.crop_params.append({'y': (H - crop_h) // 2, 'x': W - crop_w, 'h': crop_h, 'w': crop_w})
        
        self.n_positions = len(self.crop_params)
        self.original_indices = self.indices.copy()

    def __len__(self) -> int:
        """Returns the total number of cropped samples."""
        return len(self.original_indices) * self.n_positions

    def __getitem__(self, idx: int) -> MultiTask:
        """
        Retrieves a cropped sample from the dataset.
        The index deterministically selects an original image and a crop position.
        :param idx: The index of the cropped sample to retrieve.
        :type idx: int
        :return: A MultiTask object containing the cropped scan and masks as a mini-batch of size 1.
        :rtype: MultiTask
        """
        if idx >= self.__len__():
            raise IndexError("Index out of range")
            
        original_idx_in_split = idx // self.n_positions
        position_idx = idx % self.n_positions
        
        # Get the actual HDF5 index from the parent's indices
        real_h5_idx = self.original_indices[original_idx_in_split]
        
        # Load full-size data
        scan_np = self.images[real_h5_idx, ...]
        masks_np = self.masks[real_h5_idx, ...]
        
        # Get crop parameters
        params = self.crop_params[position_idx]
        y, x, h, w = params['y'], params['x'], params['h'], params['w']
        
        # Perform cropping on numpy arrays
        scan_np_cropped = scan_np[y:y+h, x:x+w, :]
        masks_np_cropped = masks_np[y:y+h, x:x+w, :]
        
        # --- The rest of this logic is from the parent's __getitem__ ---
        
        # to torch tensor, shape (C, H, W) for scan and (N, H, W) for masks for augmentation
        scan_tensor = torch.from_numpy(scan_np_cropped).permute(2, 0, 1).float()
        masks_tensor = torch.from_numpy(masks_np_cropped).permute(2, 0, 1).float()

        if self.struct_augmentations or self.channel_augmentations:
            scan_tensor, masks_tensor = self._augmentation(scan_tensor, masks_tensor)
        
        return MultiTask(
            src=scan_tensor.unsqueeze(0),
            tgt={self.task_name: masks_tensor.unsqueeze(0)},
            task_mapping={self.task_name: torch.tensor([0], dtype=torch.long)},
            origin=[self.sources[real_h5_idx].decode('utf-8')],
            scan_ids=[self.scan_ids[real_h5_idx]]
        )