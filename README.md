## ctseg - medical image segmentation project

The goal of this project is to contribute to Kaggle competition https://www.kaggle.com/competitions/covid-segmentation/

In this project I try to establish flexible multi-task multi-stage training pipeline for transformer-based segmentation models.

The project is currently under active development stage.

Project is stuctured as follows:
```
├── ctseg/ # root project directory
│   ├── __init__.py
│   ├── _globals_.py # global definitions used in this project
│   ├── models/ # contains model baseclass and it's implementations
│   ├── modules/ # contains custom modules
│   ├── tests/ # unit tests for models and their components
│   ├── data_types.py # contains main data types used in this project
│   ├── datasets.py # contains datasets definitions
│   ├── config.py # contains configuration dataclasses
│   ├── registry.py # project component registry
│   ├── metric.py # metrics used in this project
│   ├── loss.py # loss functions used in this project
│   ├── task.py # task abstraction, governs multi-task learning
│   ├── callbacks.py # custom Lightning callbacks
│   └── utils.py 
├── data/ # data directory
│   ├── sources.md # description of data sources
│   ├── raw/ # contain
│   └── processed/ # contains processed data in hdf5 format
├── scripts/ # scripts for model training and evaluation
├── configs/ # .yaml configurations for scripts
├── models/ # .yaml model configurations and weights of the best models
├── notebooks/ # contains .ipynb notebooks with data and model showcases
├── mlruns/ # MLflow default artifact log directory
├── MLproject # configures mlflow entry points
├── mlflow.db # contains experiment logs
├── mlflow.sh # bash snippet for starting MLFlow server
├── environment.yml # minimal conda environment configuration
├── pyproject.toml # project configuration
├── WORKFLOW.md # describes how to use this repository
├── STEPS.md # to-do list
├── review.md # auto-generated review on medical segmentation
└── README.md # this file
```
