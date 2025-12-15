
import lightning as L
import torch
import numpy as np
import matplotlib.pyplot as plt
import io
import mlflow

from ctseg.data_types import MultiTask, plot_ct_scan


class PredictionLogger(L.Callback):
    """
    Logs a batch of validation predictions to MLflow.
    """
    def __init__(self, num_samples: int = 4, every_n_epochs: int = 10):
        super().__init__()
        self.num_samples = num_samples
        self.every_n_epochs = every_n_epochs

    def on_validation_epoch_end(self, trainer: L.Trainer, pl_module: L.LightningModule):
        if (trainer.current_epoch + 1) % self.every_n_epochs != 0:
            return

        if not trainer.val_dataloaders:
            return
            
        # Get a batch of data
        val_batch: MultiTask = next(iter(trainer.val_dataloaders))
        val_batch = val_batch.to(pl_module.device)
        
        # Get predictions
        with torch.no_grad():
            pl_module.eval()
            predictions_logits = pl_module(val_batch.src)
            pl_module.train()

        # Ensure predictions is a tensor
        if isinstance(predictions_logits, dict):
            predictions_logits = predictions_logits[next(iter(predictions_logits))]

        # --- Create Plot ---
        scans_cpu = val_batch.src.cpu()
        labels_cpu = val_batch.tgt.get('segmentation', torch.zeros_like(scans_cpu)).cpu()
        preds_cpu = predictions_logits.cpu()
        
        num_classes = preds_cpu.shape[1]
        pred_indices = torch.argmax(preds_cpu, dim=1)
        pred_masks = torch.nn.functional.one_hot(pred_indices, num_classes=num_classes).permute(0, 3, 1, 2)

        num_samples_to_log = min(self.num_samples, len(scans_cpu))
        fig, axes = plt.subplots(
            nrows=num_samples_to_log, 
            ncols=2, 
            figsize=(10, 5 * num_samples_to_log),
            squeeze=False
            )
        fig.suptitle(f"Epoch {trainer.current_epoch + 1} Predictions", fontsize=16)

        for i in range(num_samples_to_log):
            scan_id = val_batch.scan_ids[i]
            source = val_batch.origin[i]

            plot_ct_scan(
                scan=scans_cpu[i],
                masks=labels_cpu[i],
                ax=axes[i, 0],
                source=source,
                scan_id=scan_id,
                title_prefix="Images: "
            )

            plot_ct_scan(
                scan=scans_cpu[i],
                masks=pred_masks[i].float(),
                ax=axes[i, 1],
                source=source,
                scan_id=scan_id,
                title_prefix="Prediction: "
            )

        plt.tight_layout(rect=[0, 0.03, 1, 0.95])
        
        # Log to MLflow
        if trainer.logger and hasattr(trainer.logger.experiment, "log_figure"):
            trainer.logger.experiment.log_figure(
                trainer.logger.run_id,
                fig,
                f"predictions_epoch_{trainer.current_epoch + 1}.png"
            )
        
        plt.close(fig)

