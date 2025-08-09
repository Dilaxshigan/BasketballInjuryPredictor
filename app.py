from data_preparation import load_sample_data
from feature_engineering import calculate_ewma_acwr, create_features
from model_training import train_models
import pandas as pd
import os


def main():
    # Create directories
    os.makedirs('models', exist_ok=True)
    os.makedirs('data', exist_ok=True)

    # 1. Load data
    print("Loading data...")
    df = load_sample_data()

    # 2. Feature engineering
    print("Calculating EWMA-ACWR...")
    df = calculate_ewma_acwr(df)
    df = create_features(df)

    # Save processed data
    df.to_csv('data/processed_data.csv', index=False)

    # 3. Model training
    print("Training models...")
    lr_model, rf_model = train_models(df)

    print("\nModel training complete!")


if __name__ == "__main__":
    main()