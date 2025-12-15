conda activate ctseg
mlflow server #--backend-store-uri 'sqlite:///mlflow.db' #--registry-store-uri 'sqlite:///registry.db' --default-artifact-root 'sqlite:///artifacts.db'
