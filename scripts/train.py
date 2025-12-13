import argparse
import mlflow
import torch
import lightning as L
from lightning.pytorch.loggers import MLFlowLogger
from dataclasses import asdict

from ctseg.config import create_dataloaders, create_callbacks_list, load_config

torch.set_float32_matmul_precision('medium')

def train(*config_paths: str):
    """
    Main training script for the CT segmentation project
    """
    # --- Configuration ---
    config = load_config(*config_paths)

    # --- MLflow Setup ---
    mlflow.set_tracking_uri(config.mlflow.tracking_uri)
    mlflow.set_experiment(config.mlflow.experiment_name)
    
    # --- Create Components from Config ---
    model = config.model.create()
    
    train_loader, val_loader = create_dataloaders(config.datasets, config.augmentations)

    optimizer = config.optimizer.create(model.parameters())
    
    scheduler = None
    if config.scheduler:
        scheduler = config.scheduler.create(optimizer)
        
    # Attach optimizer and scheduler to the model for lightning's configure_optimizers hook
    model.attach_optimizers(optimizer, scheduler)

    callbacks = create_callbacks_list(config.callbacks)

    # --- Training ---
    mlflow_logger = MLFlowLogger(
        experiment_name=config.mlflow.experiment_name,
        tracking_uri=config.mlflow.tracking_uri
    )

    trainer = L.Trainer(
        accelerator=config.trainer.accelerator,
        strategy=config.trainer.strategy,
        devices=config.trainer.devices,
        precision=config.trainer.precision,
        max_epochs=config.trainer.epochs,
        logger=mlflow_logger,
        callbacks=callbacks,
        gradient_clip_val=config.trainer.gradient_clip_val,
        accumulate_grad_batches=config.trainer.accumulate_grad_batches,
        log_every_n_steps=config.trainer.log_every_n_steps,
    )

    with mlflow.start_run() as run:
        print(f"Starting MLflow Run: {run.info.run_name}")
        # Log parameters from the config dataclasses
        mlflow.log_params(asdict(config))
        # mlflow.log_params(asdict(config.optimizer))
        # mlflow.log_params(asdict(config.trainer))
        # if config.scheduler:
            # mlflow.log_params(asdict(config.scheduler))
        # if config.mlflow:
            # mlflow.log_params(asdict(config.mlflow))
        
        # This will log all config paths, which is not ideal, but works for now.
        for config_path in config_paths:
            mlflow.log_artifact(config_path, "config")

        trainer.fit(model, train_dataloaders=train_loader, val_dataloaders=val_loader)

        # Log the trained model
        mlflow.pytorch.log_model(
            pytorch_model=model,
            artifact_path=f"{model.__class__.__name__}"
        )
        print("Model logged to MLflow.")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Train a segmentation model.")
    parser.add_argument(
        '--model', type=str, required=True, help="Path to the model configuration file."
    )
    parser.add_argument(
        '--config', type=str, required=False, help="Path to the base experiment configuration file.", default='configs/train.yaml'
        )
    args = parser.parse_args()
    train(args.config, args.model)
