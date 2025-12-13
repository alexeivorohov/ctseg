
import unittest
import torch

from ctseg.modules.swin import window_partition, window_reverse, PatchMerging, SwinBlock

class TestSwinModule(unittest.TestCase):

    def setUp(self):
        self.batch_size = 4
        self.height = 128
        self.width = 128
        self.dim = 64
        self.window_size = 8

        self.input_tensor = torch.randn(self.batch_size, self.height, self.width, self.dim)

    def test_window_partition_and_reverse(self):
        """Test if window_partition and window_reverse are inverse operations."""
        windows = window_partition(self.input_tensor, self.window_size)
        
        # Check window shape
        num_windows_h = self.height // self.window_size
        num_windows_w = self.width // self.window_size
        self.assertEqual(windows.shape, (self.batch_size * num_windows_h * num_windows_w, self.window_size, self.window_size, self.dim))

        reversed_tensor = window_reverse(windows, self.window_size, self.height, self.width)
        
        # Check reversed tensor shape
        self.assertEqual(reversed_tensor.shape, self.input_tensor.shape)
        
        # Check if the reversed tensor is close to the original
        self.assertTrue(torch.allclose(self.input_tensor, reversed_tensor, atol=1e-6))

    def test_patch_merging(self):
        """Test the PatchMerging module."""
        input_dim = self.dim
        output_dim = self.dim * 2
        patch_merging = PatchMerging(input_dim, output_dim)
        
        merged_tensor = patch_merging(self.input_tensor)
        
        # Check output shape
        self.assertEqual(merged_tensor.shape, (self.batch_size, self.height // 2, self.width // 2, output_dim))

    def test_swin_block_non_shifted(self):
        """Test the SwinBlock in non-shifted window mode."""
        d_model = self.dim
        nhead = 4
        input_resolution = (self.height, self.width)
        
        swin_block = SwinBlock(
            d_model=d_model,
            input_resolution=input_resolution,
            nhead=nhead,
            window_size=self.window_size,
            dim_feedforward=d_model * 2,
            shifted=False
        )
        
        output_tensor = swin_block(self.input_tensor)
        
        # Check output shape
        self.assertEqual(output_tensor.shape, self.input_tensor.shape)

    def test_swin_block_shifted(self):
        """Test the SwinBlock in shifted window mode."""
        d_model = self.dim
        nhead = 4
        input_resolution = (self.height, self.width)
        
        swin_block = SwinBlock(
            d_model=d_model,
            input_resolution=input_resolution,
            nhead=nhead,
            window_size=self.window_size,
            dim_feedforward=d_model * 2,
            shifted=True
        )
        
        output_tensor = swin_block(self.input_tensor)
        
        # Check output shape
        self.assertEqual(output_tensor.shape, self.input_tensor.shape)

if __name__ == '__main__':
    unittest.main()
