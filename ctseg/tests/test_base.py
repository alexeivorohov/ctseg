import traceback

import unittest
import torch
import torch.nn as nn
import lightning as L
from typing import Type, Dict, List

from ctseg.models.base import MultiTaskBase
from ctseg.data_types import BatchedScan

from ctseg.modules.heads import SegmentationHead
class DummyModel(MultiTaskBase):
    def __init__(self, tasks: List[str]):
        super().__init__(tasks=tasks)
        self.conv_layer = torch.nn.Conv2d(in_channels=1, out_channels=1, kernel_size=3, padding=1)
        
        # Populate self.heads based on the tasks passed to the constructor
        # Assuming all tasks in DummyModel are segmentation tasks
        if self.heads['segmentation'] is None:
            self.heads['segmentation'] = nn.ModuleDict()
        for task_name in self.task_names:
            self.heads['segmentation'][task_name] = SegmentationHead(
                in_channels=1, # This should match the output channels of self.conv_layer
                out_channels=1,
                patch_size=1 # Assuming output resolution matches input for simplicity
            )

    def backbone_pass(self, src: torch.Tensor) -> torch.Tensor:
        processed_src = self.conv_layer(src)
        return processed_src

def fetchModelTest(model_class: Type[MultiTaskBase], run=True, tasks: List[str] = None, **kwargs):

    class TestMultiTaskBase(unittest.TestCase):

        def setUp(self):
            """Set up for the tests."""
            nonlocal tasks
            self.tasks = tasks if tasks is not None else ['ground_glass', 'consolidations']
            self.batch_size = 4
            self.height = 128
            self.width = 128
            self.in_channels = 1
            
            self.model = model_class(tasks=self.tasks, **kwargs)

            # Create a dummy batch of data consistent with CTDataset and collate_fn
            # Scans should be (B, H, W, C) - channels-last
            scans = torch.randn(self.batch_size, self.height, self.width, self.in_channels)
            
            # Masks should be a single tensor (B, H, W, N)
            num_tasks = len(self.tasks)
            masks_tensor = torch.randint(0, 2, (self.batch_size, self.height, self.width, num_tasks)).float()
            
            # Mask names should be a dict of {index: name}
            mask_names_dict = {i: name for i, name in enumerate(self.tasks)}

            self.dummy_batch = BatchedScan(
                scans=scans,
                masks=masks_tensor,
                sources=[f'source_{i}' for i in range(self.batch_size)],
                scan_ids=list(range(self.batch_size)),
                mask_names=mask_names_dict
            )

        def test_instantiation(self):
            """Test if the model can be instantiated correctly."""
            self.assertIsInstance(self.model, L.LightningModule)
            self.assertTrue(hasattr(self.model, 'multi_loss'))
            self.assertTrue(hasattr(self.model, 'task_metrics'))


        def test_training_step(self):
            """Test if the training step runs and returns a valid loss."""
            loss = self.model.training_step(self.dummy_batch, 0)
            
            self.assertIsInstance(loss, torch.Tensor)
            self.assertEqual(loss.shape, torch.Size([])) # Loss should be a scalar
            self.assertTrue(loss.requires_grad)
            loss.backward()

        def test_validation_step_and_metrics(self):
            """Test the validation step and the metric computation on epoch end."""
            # Check initial state of a metric
            self.model.task_metrics.reset()
            initial_metric_val = self.model.task_metrics['ground_glass'].compute()
            self.assertEqual(initial_metric_val, 0.0)
            
            # Run validation step
            self.model.validation_step(self.dummy_batch, 0)
            
            # Metric should be updated, but not computed for the epoch yet
            # (difficult to check state without a Trainer, but we can check it computes)
            
            # Run epoch end
            self.model.on_validation_epoch_end()
            
            # Now, the metric should have been computed and logged (in a real scenario)
            # and then reset. Let's check if it's reset.
            final_metric_val = self.model.task_metrics['ground_glass'].compute()
            self.assertEqual(final_metric_val, 0.0)

        def test_configure_optimizers(self):
            """Test the optimizer configuration."""
            optimizers, schedulers = self.model.configure_optimizers()
            self.assertEqual(len(optimizers), 1)
            self.assertIsInstance(optimizers[0], torch.optim.Optimizer)

    suite = unittest.TestSuite()
    suite.addTests(unittest.TestLoader().loadTestsFromTestCase(TestMultiTaskBase))
    if run:
        unittest.TextTestRunner().run(suite)
        return None
    else:
        return suite

if __name__ == '__main__':
    default_tasks = ['ground_glass', 'consolidations']
    TestClass = fetchModelTest(DummyModel, tasks=default_tasks)

