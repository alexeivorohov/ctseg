import argparse
import mlflow
import torch
import tempfile
import os
from captum.attr import Occlusion, visualization as viz
from typing import Tuple
import numpy as np
import matplotlib.pyplot as plt

from ctseg.config import load_config, Config
from ctseg.datasets import CTDataset
from ctseg.models.base import MultiTaskBase
from ctseg.data_types import MultiTask

class ModelWrapper(torch.nn.Module):
    def __init__(self, model: MultiTaskBase, task_name: str = 'segmentation'):
        super().__init__()
        self.model = model
        self.task_name = task_name

    def forward(self, x):
        return self.model(x)[self.task_name]

def load_model_from_run(run_id: str) -> Tuple[MultiTaskBase, Config]:
    """
    Loads a model and its configuration from a specific MLflow run.
    """
    print(f"Loading model from MLflow run: {run_id}")
    
    client = mlflow.tracking.MlflowClient()
    
    # Find config artifact
    artifacts = client.list_artifacts(run_id, "config")
    if not artifacts:
        raise RuntimeError("Could not find config artifact in the specified run.")
    
    config_path = artifacts[0].path

    with tempfile.TemporaryDirectory() as tmpdir:
        # Download config artifact
        config_local_path = client.download_artifacts(run_id, config_path, tmpdir)
        
        # Load config to get model name
        config = load_config(config_local_path)
        model_name = config.model.name

    # Load model using the model name as the artifact path
    logged_model_uri = f"runs:/{run_id}/{model_name}"
    model = mlflow.pytorch.load_model(logged_model_uri)
    model.eval()
    
    print("Model loaded successfully.")
    return model, config

def load_data_sample(config: Config, sample_idx: int) -> MultiTask:
    """
    Loads a single data sample from the validation set.
    """
    print(f"Loading data sample: {sample_idx}")
    # Assuming the first task is the one we want to get the data from
    val_dataset_config = config.tasks[0].val_dataset_config
    dataset = CTDataset(
        source=val_dataset_config.source,
        split=val_dataset_config.split,
    )
    
    if sample_idx >= len(dataset):
        raise ValueError(f"sample_idx {sample_idx} is out of range for the dataset with length {len(dataset)}")
        
    sample = dataset[sample_idx]
    print("Data sample loaded successfully.")
    return sample

def main(args):
    """
    Main function for the ablation script.
    """
    print("Starting ablation script...")
    
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    
    # 1. Load model and config
    model, config = load_model_from_run(args.run_id)
    
    # 2. Load data
    sample = load_data_sample(config, args.sample_idx)
    
    # 3. Create model wrapper
    model_wrapper = ModelWrapper(model)
    
    # 4. Implement ablation logic
    occlusion = Occlusion(model_wrapper)
    
    input_tensor = sample.src
    # The target for attribution is the class index for the segmentation mask.
    # We are interested in the "consolidations" class, which is at index 1.
    target_class = 1

    print("Computing attribution...")
    attribution = occlusion.attribute(
        input_tensor,
        sliding_window_shapes=(1, args.window_size, args.window_size),
        strides=(1, args.stride, args.stride),
        target=target_class,
        baselines=0
    )
    print("Attribution computed.")

    # 5. Visualize and save results
    print("Visualizing and saving results...")
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # Original Image
    axes[0].imshow(input_tensor.squeeze().cpu().numpy(), cmap='gray')
    axes[0].set_title('Original Image')
    axes[0].axis('off')
    
    # Ground Truth Mask
    true_mask = sample.tgt['segmentation'].squeeze().cpu().numpy()
    axes[1].imshow(true_mask, cmap='jet')
    axes[1].set_title('Ground Truth Mask')
    axes[1].axis('off')

    # Attribution Map
    attribution_np = attribution.squeeze().cpu().numpy()
    viz.visualize_image_attr(
        attribution_np,
        input_tensor.squeeze().cpu().numpy(),
        method='blended_heat_map',
        sign='all',
        show_colorbar=True,
        title='Occlusion Attribution',
        fig=fig,
        axes=axes[2],
        use_pyplot=False
    )
    
    plt.savefig(args.output_path)
    print(f"Ablation map saved to {args.output_path}")
    
    print("Ablation script finished.")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Run Captum Occlusion on a trained model.")
    
    parser.add_argument(
        '--run_id', 
        type=str, 
        required=True, 
        help="MLflow run ID of the trained model."
    )
    
    parser.add_argument(
        '--sample_idx', 
        type=int, 
        required=True, 
        help="Index of the validation sample to analyze."
    )
    
    parser.add_argument(
        '--output_path', 
        type=str, 
        default='ablation.png', 
        help="Path to save the output visualization."
    )
    
    parser.add_argument(
        '--window_size',
        type=int,
        default=16,
        help="Size of the occlusion window."
    )

    parser.add_argument(
        '--stride',
        type=int,
        default=8,
        help="Stride of the occlusion window."
    )

    args = parser.parse_args()
    main(args)