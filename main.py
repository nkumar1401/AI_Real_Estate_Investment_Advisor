# main.py
import pandas as pd
import mlflow
from src.config import DATA_PATH, EXPERIMENT_NAME
from src.processor import DataProcessor
from src.trainer import ModelTrainer

def run_pipeline():
    print("🚀 Starting Modular AI Pipeline...")
    mlflow.set_experiment(EXPERIMENT_NAME)
    
    # Load
    raw_df = pd.read_csv(DATA_PATH)
    
    # Process
    processor = DataProcessor()
    processed_df = processor.engineer_features(raw_df)
    
    # Train
    trainer = ModelTrainer(processed_df, processor.le_dict)
    trainer.train_and_log()
    
    print("✅ System Fully Operational.")

if __name__ == "__main__":
    run_pipeline()