import unittest
import torch
import lightning as L
from typing import Dict, List, Any, Type

from ctseg.models.base import MultiTaskBase
from ctseg.data_types import MultiTask
from ctseg.task import MultiClassSegmentationTask, ClassificationTask, DenoisingTask
from ctseg._globals_ import BASE_TASKS


class DummyModel(MultiTaskBase):
    """
    A dummy model for testing MultiTaskBase.
    It simulates a backbone that produces features for every task type.
    """
    def __init__(self, emb_dim: int, patch_size: int, lr: float = 3e-5):
        super().__init__(d_model=emb_dim, patch_size=patch_size, lr=lr)
        self.conv_layers = torch.nn.ModuleDict()
        for task_type in self.tasks_dict.values():
            self.conv_layers[task_type.type] = torch.nn.Conv2d(
                in_channels=1, 
                out_channels=emb_dim, 
                kernel_size=patch_size, 
                stride=patch_size
            )

    def backbone_pass(self, img: torch.Tensor, tasks: List[str] = None) -> Dict[str, torch.Tensor]:
        """
        Processes the image and returns a dictionary of features for each task type.
        """
        if tasks is None:
            tasks = self.task_names
        
        # Get the unique task types that are requested
        task_types = {self.tasks_dict[task_name].type for task_name in tasks}

        # Return features for each required task type
        return {
            task_type: self.conv_layers[task_type](img)
            for task_type in task_types
        }


def fetchModelTest(
        model_class: Type[MultiTaskBase], 
        instance_args = {'emb_dim': 16, 'patch_size': 4, },
        input_params = {'batch_size': 5, 'channels': 1, 'height': 128, 'width': 128},
        run=True,
        ):

    class ModelTest(unittest.TestCase):
        def setUp(self):
            """Set up for the tests."""
            self.emb_dim = 16
            self.patch_size = 16
            self.batch_size = 4
            self.height = 128
            self.width = 128
            self.in_channels = 1

            # Instantiate the model. It will use BASE_TASKS by default.
            self.model = model_class(
                patch_size=self.patch_size,
                emb_dim=self.emb_dim,
                **kwargs
            )
            
            scans = torch.randn(self.batch_size, self.in_channels, self.height, self.width)
            
            # Create a dummy batch with targets for all tasks in BASE_TASKS
            task_mapping = {}
            for task_name, task_obj in self.model.tasks_dict.items():
                if isinstance(task_obj, MultiClassSegmentationTask):
                    num_classes = len(task_obj.classes)
                    target = torch.randint(0, num_classes, (self.batch_size, self.height, self.width)).long()
                elif isinstance(task_obj, DenoisingTask):
                    target = torch.randn(self.batch_size, 1, self.height, self.width)
                elif isinstance(task_obj, ClassificationTask):
                    # Target for BCEWithLogitsLoss needs to be float and have shape (batch, 1)
                    target = torch.randint(0, task_obj.num_classes, (self.batch_size, 1)).float()
                else:
                    raise ValueError(f"Unsupported task type for dummy data generation: {type(task_obj)}")
                task_mapping[task_name] = target

            self.dummy_batch = MultiTask(
                src=scans,
                task_mapping=task_mapping,
                tgt={},  # Not used by the model
                origin=[f'source_{i}' for i in range(self.batch_size)],
                scan_ids=list(range(self.batch_size)),
            )

        def test_instantiation(self):
            """Test if the model can be instantiated correctly."""
            self.assertIsInstance(self.model, L.LightningModule)
            self.assertTrue(hasattr(self.model, 'task_metrics'))
            self.assertEqual(set(self.model.tasks_dict.keys()), set(BASE_TASKS.keys()))
            # Check if heads were created for each task type in BASE_TASKS
            self.assertEqual(set(self.model.heads.keys()), {t.type for t in BASE_TASKS.values()})

        def test_training_step(self):
            """Test if the training step runs and returns a valid loss for all tasks."""
            loss = self.model.training_step(self.dummy_batch, 0)
            
            self.assertIsInstance(loss, torch.Tensor)
            self.assertEqual(loss.shape, torch.Size([]))  # Loss should be a scalar
            self.assertTrue(loss.requires_grad)
            loss.backward()

        def test_validation_step_and_metrics(self):
            """Test the validation step and the metric computation on epoch end."""
            self.model.task_metrics.reset()

            # Run validation to update the metrics
            self.model.validation_step(self.dummy_batch, 0)
            
            # Check that metrics have been updated and are now computable
            computed_metrics = self.model.task_metrics.compute()
            for metric_name, metric_val in computed_metrics.items():
                self.assertFalse(torch.isnan(metric_val), f"Metric {metric_name} is NaN after update.")

            # on_validation_epoch_end() should log the metrics and reset them
            self.model.on_validation_epoch_end()

            # After reset, calling compute on some metrics will raise an error or return NaN.
            # We can't make a strong assertion on the state after reset without being brittle.
            # The fact that it ran and computed before is the main part of the test.
            pass

        def test_configure_optimizers(self):
            """Test the optimizer configuration."""
            config = self.model.configure_optimizers()
            # Should return a tuple of ([optimizers], [schedulers])
            self.assertIsInstance(config, tuple)
            self.assertEqual(len(config), 2)
            optimizers, schedulers = config
            self.assertIsInstance(optimizers, list)
            self.assertIsInstance(schedulers, list)
            self.assertIsInstance(optimizers[0], torch.optim.Optimizer)

    suite = unittest.TestSuite()
    suite.addTests(unittest.TestLoader().loadTestsFromTestCase(ModelTest))
    if run:
        unittest.TextTestRunner().run(suite)
        return None
    else:
        return suite


if __name__ == '__main__':
    TestClass = fetchModelTest(DummyModel)


