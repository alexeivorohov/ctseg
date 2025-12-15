from dataclasses import dataclass, field
from typing import Optional, Any, Type, List, Dict, Tuple

import torch
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, Subset

class OptConfigMixin:

    optimizer = None
    scheduler = None

    def attach_optimizers(self, optimizer, scheduler):
        self.optimizer = optimizer
        self.scheduler = scheduler
    
    def fetch_optimizers(self):
        optimizer = self.optimizer  
        match optimizer:
            case None: optimizer = [optim.Adam(self.parameters(), lr=3e-4)]
            case list(): pass
            case optim.Optimizer(): optimizer = [optimizer]
            case _: raise ValueError(f'Unexpected optimizer type {type(optimizer)}')
         
        scheduler = self.scheduler
        match scheduler:
            case None: 
                scheduler = [optim.lr_scheduler.ConstantLR(opt_, 0.9) for opt_ in optimizer]
            case list(): pass
            case _ if isinstance(scheduler, optim.lr_scheduler.SequentialLR):
                scheduler = [scheduler]
            case _ if isinstance(scheduler, optim.lr_scheduler._LRScheduler):
                scheduler = [scheduler]
            case _: raise ValueError(f'Unexpected scheduler type {type(scheduler)}')
 
        return (optimizer, scheduler)
    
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
        collate_fn = getattr(self, 'collate_fn', None)
        
        for name, part, shuff in zip(names, ratios, shuffle):
            part_len = int(len(indices) * part * load_ratio )
            subset = Subset(self, indices[i0: i0 + part_len])
            dataloaders[name] = DataLoader(subset, batch_size, shuff, collate_fn=collate_fn, **kwargs)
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
        collate_fn = getattr(self, 'collate_fn', None)
        indices = list(range(len(self)))
        subset = Subset(self, indices[: int(len(indices)*load_ratio)])
        return DataLoader(subset, batch_size, shuffle, collate_fn=collate_fn, **kwargs)
    


