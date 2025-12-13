import traceback

import unittest
import torch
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
            nonlocal tasks # Access the tasks from the outer scope
            self.tasks = tasks if tasks is not None else ['ground_glass', 'consolidations']
            self.batch_size = 4
            self.height = 128
            self.width = 128
            
            self.model = model_class(tasks=self.tasks, **kwargs)

            # Create a dummy batch of data
            scans = torch.randn(self.batch_size, 1, self.height, self.width)
            masks = {
                task: torch.randint(0, 2, (self.batch_size, 1, self.height, self.width)).float()
                for task in self.tasks
            }
            self.dummy_batch = BatchedScan(
                scans=scans,
                masks=masks,
                sources=[f'source_{i}' for i in range(self.batch_size)],
                scan_ids=list(range(self.batch_size)),
                mask_names=self.tasks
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

        def test_training_step_with_partial_tasks(self):
            """Test the training step with a batch containing only a subset of tasks."""
            partial_tasks = ['ground_glass']
            
            # Create a dummy batch with only one task
            scans = torch.randn(self.batch_size, 1, self.height, self.width)
            masks = {
                task: torch.randint(0, 2, (self.batch_size, 1, self.height, self.width)).float()
                for task in partial_tasks
            }
            partial_batch = BatchedScan(
                scans=scans,
                masks=masks,
                sources=[f'source_{i}' for i in range(self.batch_size)],
                scan_ids=list(range(self.batch_size)),
                mask_names=partial_tasks
            )
            
            # The model is initialized with all tasks
            model = model_class(tasks=self.tasks, **kwargs) # Use model_class instead of DummyModel
            
            # This should run without errors
            try:
                loss = model.training_step(partial_batch, 0)
                self.assertIsInstance(loss, torch.Tensor)
                self.assertEqual(loss.shape, torch.Size([]))
                self.assertTrue(loss.requires_grad)
                loss.backward()
            except Exception as e:
                self.fail(f"training_step failed with partial batch: {e}\n{traceback.format_exc()}")

        def test_validation_step_with_partial_tasks(self):
            """Test the validation step with a batch containing only a subset of tasks."""
            partial_tasks = ['ground_glass']
            
            scans = torch.randn(self.batch_size, 1, self.height, self.width)
            masks = {
                task: torch.randint(0, 2, (self.batch_size, 1, self.height, self.width)).float()
                for task in partial_tasks
            }
            partial_batch = BatchedScan(
                scans=scans,
                masks=masks,
                sources=[f'source_{i}' for i in range(self.batch_size)],
                scan_ids=list(range(self.batch_size)),
                mask_names=partial_tasks
            )
            
            model = model_class(tasks=self.tasks, **kwargs) # Use model_class instead of DummyModel
            
            try:
                model.validation_step(partial_batch, 0)
            except Exception as e:
                self.fail(f"validation_step failed with partial batch: {e}\n{traceback.format_exc()}")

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

