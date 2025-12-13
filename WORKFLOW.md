### Setting up environment

Environment for this project can be set up in two steps:

Step 1: Minimal python installation
```sh
conda env create -f environment.yml
```
Step 2: Installation of necessary packages and the project itself in this environment
```sh
conda activate ctseg
pip install -e .
```
This is done since conda oftely fails to build pytorch with cuda enabled.

### Running scripts

As usual, any script in this environment can be run with
```sh
conda activate ctseg
python scripts/train.py
```
or with
```sh
conda run -n scripts/train.py
```
Since jupyter and ipykernel are installed, this environment can also be used as kernel for jupyter notebooks.

### MLFlow

This project is configured to use MLflow for experiment tracking, model logging, and visualization.

**1. Start the MLflow Tracking Server:**
Before running any training or experiment scripts, you need to start the MLflow tracking server. This server will store your experiment metadata, parameters, metrics, and artifacts.

Open a separate terminal and run the following command from the project root directory:
```sh
bash mlflow.sh
```
This command starts a local MLflow server, typically accessible at `http://127.0.0.1:5000`. The server needs to remain running in this terminal throughout your experiments.

**2. Experiment Configuration:**
The `configs/train.yaml` file is configured to automatically connect to the MLflow database running at `sqlite:///mlflow.db`. The `tracking_uri` is set to this address, and an `experiment_name` is defined for organizing your runs.

**3. Automatic Logging:**
When you run the training script (`scripts/train.py`), it automatically logs the following to the MLflow server:
*   **Parameters:** All configuration parameters used for the run.
*   **Artifacts:** The configuration files used for the experiment.
*   **Metrics:** Training and validation metrics (e.g., loss, Jaccard Index).
*   **Model:** The trained PyTorch model.
*   **Visualizations:** For the first batch of every validation epoch, the model generates and logs plots comparing the ground truth masks with the model's predicted masks.

**4. Viewing Experiments:**
To view your experiment runs, open your web browser and navigate to the address where the MLflow server is running (e.g., `http://127.0.0.1:5000`). Here, you can compare runs, examine parameters, metrics, artifacts, and view the logged visualizations.