import numpy as np
import pandas as pd
from joblib import load

# Inference script using LOOCV logic from classifier_loocv.py

def run_inference_with_saved_model(new_data_path, output_path, model_path):
    # Load new data
    df = pd.read_excel(new_data_path)

    # Subtitute for the feautures you used to train the model
    input_features = [
        'age_at_consent', 'added_nihss_7', 'diagct_ivh_volume',
        'treatment_group', 'Overlap Haematoma', 'Tract Interruption'
    ]
    # Drop missing values for required columns (not sure if you have any missing)
    df = df.dropna(subset=input_features)
    X = df[input_features]

    # Load trained model
    model = load(model_path)
    prob = model.predict_proba(X)[:, 1]
    # Not sure if we need to change this threshold or not
    pred = (prob >= 0.5).astype(int)

    # Save results
    results_df = df.copy()
    results_df['PredProb'] = prob # Raw probabilities
    results_df['PredClass'] = pred # Binary predictions
    results_df.to_csv(output_path, index=False)
    print(f"Inference results saved to {output_path}")

if __name__ == "__main__":
    # Change to your dataset path and saved model path
    new_data_path = '/Users/user/Documents/MISTIE/MISTIE_stats/surgery_linear_regression_0.xlsx'
    output_path = 'inference_results.csv'
    model_path = 'logreg_loocv_model.joblib'
    run_inference_with_saved_model(new_data_path, output_path, model_path)
