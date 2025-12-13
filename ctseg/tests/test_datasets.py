
import unittest
import os
import h5py
import numpy as np
import torch
import pathlib
from torch.utils.data import DataLoader

from ctseg.datasets import CTDataset, CTCropDataset
from ctseg.data_types import CTScan
from ctseg._globals_ import DATA_PATH, SEGM_MASKS_ORDER

class TestDatasets(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        """Create a dummy HDF5 file for all tests in this class."""
        cls.h5_filename = 'test_data.h5'
        cls.h5_path = DATA_PATH / cls.h5_filename
        
        # Ensure data directory exists
        os.makedirs(DATA_PATH, exist_ok=True)

        cls.num_samples = 20
        cls.img_height = 128
        cls.img_width = 128
        cls.img_channels = 1
        cls.mask_channels = len(SEGM_MASKS_ORDER)

        with h5py.File(cls.h5_path, 'w') as f:
            f.create_dataset('images', (cls.num_samples, cls.img_height, cls.img_width, cls.img_channels), dtype='f4')
            f.create_dataset('masks', (cls.num_samples, cls.img_height, cls.img_width, cls.mask_channels), dtype='u1')
            
            # Create splits: 10 train, 5 val, 5 test
            splits = [b'train'] * 10 + [b'val'] * 5 + [b'test'] * 5
            f.create_dataset('split', data=splits)
            
            sources = [f'source_{i}'.encode('utf-8') for i in range(cls.num_samples)]
            f.create_dataset('source', data=sources)

            scan_ids = np.arange(cls.num_samples, dtype='i4')
            f.create_dataset('scan_id', data=scan_ids)

    @classmethod
    def tearDownClass(cls):
        """Remove the dummy HDF5 file after all tests."""
        if os.path.exists(cls.h5_path):
            os.remove(cls.h5_path)

    def test_ctdataset_instantiation(self):
        """Test if CTDataset can be instantiated correctly."""
        dataset = CTDataset(source=self.h5_filename)
        self.assertIsInstance(dataset, CTDataset)
        self.assertEqual(len(dataset), self.num_samples)

    def test_ctdataset_split(self):
        """Test if CTDataset correctly filters data based on the split."""
        train_dataset = CTDataset(source=self.h5_filename, split='train')
        self.assertEqual(len(train_dataset), 10)
        
        val_dataset = CTDataset(source=self.h5_filename, split='val')
        self.assertEqual(len(val_dataset), 5)
        
        test_dataset = CTDataset(source=self.h5_filename, split='test')
        self.assertEqual(len(test_dataset), 5)

    def test_ctdataset_getitem(self):
        """Test if __getitem__ returns a valid CTScan object."""
        dataset = CTDataset(source=self.h5_filename)
        item = dataset[0]
        
        self.assertIsInstance(item, CTScan)
        self.assertEqual(item.scan.shape, (self.img_channels, self.img_height, self.img_width))
        self.assertEqual(item.masks.shape, (self.mask_channels, self.img_height, self.img_width))
        self.assertIsInstance(item.source, str)
        self.assertIsInstance(item.scan_id, np.int32)

    def test_ctdataset_dataloader_multiprocessing(self):
        """Test if CTDataset works with DataLoader and multiprocessing."""
        dataset = CTDataset(source=self.h5_filename, split='train')
        # num_workers > 0 tests the __getstate__ and __setstate__ logic
        loader = DataLoader(dataset, batch_size=4, shuffle=True, num_workers=2, collate_fn=dataset.collate_fn)
        
        try:
            for batch in loader:
                # Scans should now be (B, C, H, W)
                self.assertEqual(batch.scans.shape, (4, self.img_channels, self.img_height, self.img_width))
                
                # Masks should now be (B, N, H, W)
                self.assertIsInstance(batch.masks, torch.Tensor)
                num_masks = len(dataset.mask_names)
                self.assertEqual(batch.masks.shape, (4, num_masks, self.img_height, self.img_width))
                break # Just check one batch
        except Exception as e:
            self.fail(f"DataLoader with multiprocessing failed: {e}")

    def test_ctcropdataset_instantiation_and_len(self):
        """Test CTCropDataset instantiation and length calculation."""
        crop_fraction = 4
        crop_dataset = CTCropDataset(source=self.h5_filename, split='val', crop_fraction=crop_fraction)
        
        # Expect 5 (val split) * 5 (crops per image) = 25 samples
        self.assertEqual(len(crop_dataset), 5 * 5)
        
    def test_ctcropdataset_getitem(self):
        """Test if CTCropDataset returns a correctly cropped sample."""
        crop_fraction = 4
        crop_h = self.img_height // crop_fraction
        crop_w = self.img_width // crop_fraction
        
        crop_dataset = CTCropDataset(source=self.h5_filename, crop_fraction=crop_fraction)
        item = crop_dataset[0] # First crop of the first image
        
        self.assertIsInstance(item, CTScan)
        self.assertEqual(item.scan.shape, (self.img_channels, crop_h, crop_w))
        self.assertEqual(item.masks.shape, (self.mask_channels, crop_h, crop_w))
        
        # Test an index that corresponds to a different crop position
        item_pos_2 = crop_dataset[1] 
        self.assertEqual(item_pos_2.scan.shape, (self.img_channels, crop_h, crop_w))


if __name__ == '__main__':
    unittest.main()
