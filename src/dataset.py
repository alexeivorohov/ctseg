from dataclasses import dataclass, field
from typing import Optional, Any, Type, List, Dict, Tuple
import pathlib

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import torch
from torch.utils.data import DataLoader, Dataset, Subset
import h5py

from src._globals_ import DATA_PATH, MASK_NAMES


import matplotlib.patches as mpatches

@dataclass
class CTScan:
    scan: np.ndarray
    '''512x512x1 - original ct scan'''
    masks: np.ndarray
    '''512x512xN - segmentation masks'''
    source: str
    '''source of the scan'''
    scan_id: int
    '''id of the scan within the source'''
    mask_names: List[str] = field(default_factory=lambda: MASK_NAMES)
    '''List of Nxstr - segmentation masks names'''

    def show(self, figsize: Tuple[int, int] = (10, 10), alpha: float = 0.5):
        sns.set_style("white")
        
        num_masks = self.masks.shape[-1]
        fig, ax = plt.subplots(figsize=figsize)

        # Display the CT scan
        ax.imshow(self.scan.squeeze(), cmap='gray')
        
        # Define a colormap for masks
        colors = sns.color_palette("hls", num_masks)
        
        # Create legend patches
        legend_patches = []
        for i in range(num_masks):
            legend_patches.append(mpatches.Patch(color=colors[i], label=self.mask_names[i]))

        # Overlay the masks
        for i in range(num_masks):
            mask = self.masks[..., i]
            # Create a colored overlay for each mask
            colored_mask = np.zeros((*mask.shape, 4))
            colored_mask[mask > 0] = [*colors[i], alpha] # Add alpha channel
            ax.imshow(colored_mask)

        ax.set_title(f"Source: {self.source}, Scan ID: {self.scan_id}")
        ax.axis('off')
        ax.legend(handles=legend_patches) # Add this line to display the legend
        plt.show()
        return fig, ax
    
    def tensor(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Converts scan and masks to PyTorch tensors."""
        scan_tensor = torch.from_numpy(self.scan).permute(2, 0, 1).float()
        masks_tensor = torch.from_numpy(self.masks).permute(2, 0, 1).float()
        return scan_tensor, masks_tensor

    @classmethod
    def from_tensor(cls, scan_tensor: torch.Tensor, masks_tensor: torch.Tensor, source: str, scan_id: int, mask_names: List[str] = None):
        """Creates a CTScan object from PyTorch tensors."""
        if mask_names is None:
            mask_names = MASK_NAMES
        scan = scan_tensor.permute(1, 2, 0).numpy()
        masks = masks_tensor.permute(1, 2, 0).numpy()
        return cls(scan, masks, source, scan_id, mask_names)

class LazyLoadersMixin:

    def get_loaders(
            self,
            names: Optional[List[str]] = ['train', 'val'],
            ratios: Optional[List[float]] = [0.9, 0.1],
            shuffle: Optional[List[bool]] = [True, False],
            batch_size: int = 8,
            load_ratio: float = 1.0,
            **kwargs,
        ) -> Dict[str, DataLoader]:
        """Fetches several dataloaders from this dataset.

        :param names: Names for dataloaders (e.g., 'train', 'val'),
            defaults to ['train', 'val'].
        :type names: Optional[List[str]], optional
        :param ratios: Split ratios for datasets, defaults to [0.9, 0.1].
        :type ratios: Optional[List[float]], optional
        :param shuffle: Whether to shuffle each split, defaults to [True, False].
        :type shuffle: Optional[List[bool]], optional
        :param batch_size: The batch size for the dataloaders, defaults to 8.
        :type batch_size: int, optional
        :param load_ratio: Fraction of the dataset to load, defaults to 1.0.
        :type load_ratio: float, optional
        :return: A dictionary of dataloaders.
        :rtype: Dict[str, DataLoader]
        """
        indices = list(range(len(self)))
        i0 = 0
        dataloaders: Dict[str, DataLoader] = {}
        
        for name, part, shuff in zip(names, ratios, shuffle):
            part_len = int(len(indices) * part * load_ratio )
            subset = Subset(self, indices[i0: i0 + part_len])
            dataloaders[name] = DataLoader(subset, batch_size, shuff, **kwargs)
            i0 += part_len        
            
        return dataloaders

    def loader(self, batch_size: int = 8, shuffle: bool =True, load_ratio: float = 1.0, **kwargs) -> DataLoader:
        """Creates a single dataloader from the dataset.

        :param batch_size: The batch size for the dataloader, defaults to 8.
        :type batch_size: int, optional
        :param shuffle: Whether to shuffle the data, defaults to True.
        :type shuffle: bool, optional
        :param load_ratio: Fraction of the dataset to load, defaults to 1.0.
        :type load_ratio: float, optional
        :return: A dataloader.
        :rtype: DataLoader
        """
        indices = list(range(len(self)))
        subset = Subset(self, indices[: int(len(indices)*load_ratio)])
        return DataLoader(subset, batch_size, shuffle, **kwargs)

class CTDataset(Dataset, LazyLoadersMixin):
    def __init__(self, h5_path: pathlib.Path, mask_names: List[str] = None):
        if mask_names is None:
            mask_names = MASK_NAMES
        self.h5_path = h5_path
        self.mask_names = mask_names
        
        # Keep file handle open for lazy loading
        self.h5_file = h5py.File(self.h5_path, 'r')
        self.images = self.h5_file['images']
        self.masks = self.h5_file['masks']
        self.sources = self.h5_file['source']
        self.scan_ids = self.h5_file['scan_id']

    def __len__(self):
        return self.images.shape[0]
    
    def get_scan(self, idx):
        scan_np = self.images[idx, ...]
        masks_np = self.masks[idx, ...]
        source = self.sources[idx].decode('utf-8')
        scan_id = self.scan_ids[idx]
        
        return CTScan(scan_np, masks_np, source, scan_id, mask_names=MASK_NAMES)

    def __getitem__(self, idx) -> Dict[str, torch.Tensor]:

        scan_np = self.images[idx, ...]
        masks_np = self.masks[idx, ...]
        
        return {
            'src': torch.tensor(scan_np).permute(2, 0, 1), 
            'tgt': torch.tensor(masks_np).permute(2, 0, 1)
        }

    def __del__(self):
        if hasattr(self, 'h5_file'):
            try:
                self.h5_file.close()
            except TypeError:
                pass

if __name__ == '__main__':
    # --- This part assumes you have already run scripts/process_data.py ---
    
    h5_path = DATA_PATH / 'ct_scans.h5'
    if not h5_path.exists():
        print(f"Error: {h5_path} not found. Please run scripts/process_data.py first.")
    else:
        # Test CTScan visualization with data from HDF5
        with h5py.File(h5_path, 'r') as hf:
            scan_0 = CTScan(hf['images'][0, ...], hf['masks'][0, ...], hf['source'][0].decode('utf-8'), hf['scan_id'][0])
            fig, ax = scan_0.show()
            fig.savefig('test.png', format='png')

        # Test CTDataset
        dataset = CTDataset(h5_path)
        scan_tensor, masks_tensor = dataset[0].values()
        print("Tensor shapes from CTDataset:")
        print(scan_tensor.shape)
        print(masks_tensor.shape)
        
        # Test from_tensor
        # We need to get source and scan_id for the first item to test from_tensor
        source_0 = dataset.sources[0].decode('utf-8')
        scan_id_0 = dataset.scan_ids[0]
        ct_scan_from_tensor = CTScan.from_tensor(scan_tensor, masks_tensor, source_0, scan_id_0)
        fig, ax = ct_scan_from_tensor.show()
        fig.savefig('test_2.png', format='png')
        
        # Test DataLoader
        dataloader = dataset.loader(batch_size=4)
        for i, batch in enumerate(dataloader):
            print(f"Batch {i+1} shapes: {batch['tgt'].shape}, {batch['src'].shape}")
            if i == 0:  # Only show first batch
                break