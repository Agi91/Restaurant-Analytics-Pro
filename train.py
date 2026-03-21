# ==============================================================================
# PROJECT: RESTAURANT-ANALYTICS-PRO
# MODULE: NEURAL TRAINING ENGINE (OFFLINE/ON-THE-FLY)
# ARCHITECT: UMASHANKAR SAHU
# ==============================================================================

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
import joblib
import os
import time

def execute_neural_training(dataset_path="dataset.csv"):
    """
    Ingests the dataset, preprocesses features, and trains the 
    Random Forest Regressor core.
    """
    print("--- [SYSTEM] INITIALIZING NEURAL TRAINING CORE ---")
    start_time = time.time()

    if not os.path.exists(dataset_path):
        print(f"--- [ERROR] DATASET NOT FOUND AT {dataset_path} ---")
        return None

    # 1. DATA INGESTION
    df = pd.read_csv(dataset_path)

    # 2. FEATURE ENGINEERING & PREPROCESSING
    # We focus on numeric drivers for the prediction engine
    df['Average Cost for two'] = pd.to_numeric(df['Average Cost for two'], errors='coerce').fillna(0)
    df['Votes'] = pd.to_numeric(df['Votes'], errors='coerce').fillna(0)
    df['Price range'] = pd.to_numeric(df['Price range'], errors='coerce').fillna(1)
    df['Aggregate rating'] = pd.to_numeric(df['Aggregate rating'], errors='coerce').fillna(0.0)

    # Define Feature Matrix (X) and Target Vector (y)
    X = df[['Average Cost for two', 'Votes', 'Price range']]
    y = df['Aggregate rating']

    # 3. DATA SPLITTING (For Validation)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # 4. MODEL ARCHITECTURE: RANDOM FOREST ENSEMBLE
    print(f"--- [INFO] TRAINING ON {len(X_train)} SAMPLES ---")
    
    neural_engine = RandomForestRegressor(
        n_estimators=150, 
        max_depth=15, 
        random_state=42,
        n_jobs=-1 # Using all CPU cores for speed
    )

    # Execute Fit
    neural_engine.fit(X_train, y_train)

    # 5. PERFORMANCE EVALUATION
    predictions = neural_engine.predict(X_test)
    accuracy_score = r2_score(y_test, predictions)
    error_margin = mean_absolute_error(y_test, predictions)

    end_time = time.time()
    
    print("--- [SUCCESS] TRAINING COMPLETE ---")
    print(f"--- [METRIC] R2 SCORE: {accuracy_score:.4f} ---")
    print(f"--- [METRIC] MAE: {error_margin:.4f} ---")
    print(f"--- [TIME] DURATION: {round(end_time - start_time, 2)}s ---")

    # 6. RETURN TRAINED MODEL OBJECT
    return neural_engine

if __name__ == "__main__":
    # Model train 
    model = execute_neural_training()
    
   
    if model is not None:
        import joblib
        joblib.dump(model, 'nexus_model.pkl')
        print("--- [STORAGE] MODEL SAVED AS nexus_model.pkl ---")