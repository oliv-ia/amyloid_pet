import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import LeaveOneOut
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    roc_auc_score, accuracy_score, recall_score, precision_score,
    f1_score, confusion_matrix, roc_curve
)
import matplotlib.pyplot as plt
from joblib import dump

# Leave one out cross validation function
# This is a function- a function is a reusable piece of code that can be called later with different parameters
def evaluate_logistic_loocv(X, y):
    loo = LeaveOneOut()
    
    y_true_all = []
    y_prob_all = []
    y_pred_all = []
    
    # Added scaling to the regression classifier 
    classifier = Pipeline([
        ('scaler', StandardScaler()),
        ('logreg', LogisticRegression( solver='lbfgs', max_iter=1000))
    ])
    # Here we iterate over all possible locv train/test splits 
    for train_idx, test_idx in loo.split(X):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
        
        classifier.fit(X_train, y_train)
        prob = classifier.predict_proba(X_test)[:, 1]
        pred = (prob >= 0.5).astype(int)  # default threshold, we can change this
        
        # Add results of this model to results list
        y_true_all.extend(y_test)
        y_prob_all.extend(prob)
        y_pred_all.extend(pred)
    
    # Convert lists to arrays 
    y_true_all = np.array(y_true_all)
    y_prob_all = np.array(y_prob_all)
    y_pred_all = np.array(y_pred_all)
    
    #  Calculating the evaluation metrics
    auc = roc_auc_score(y_true_all, y_prob_all)
    acc = accuracy_score(y_true_all, y_pred_all)
    sensitivity = recall_score(y_true_all, y_pred_all)  # TPR
    precision = precision_score(y_true_all, y_pred_all)
    f1 = f1_score(y_true_all, y_pred_all)
    tn, fp, fn, tp = confusion_matrix(y_true_all, y_pred_all).ravel()
    specificity = tn / (tn + fp)
    
    # Results summary
    # This here we're defning a new dataframe to store the results
    results = pd.DataFrame({
        'Metric': ['ROC-AUC', 'Accuracy', 'Sensitivity', 'Specificity', 'Precision', 'F1-score'],
        'Value': [auc, acc, sensitivity, specificity, precision, f1]
    })
    
    return results, y_true_all, y_prob_all, y_pred_all

# Function to plot the ROC curve
def plot_roc_curve(y_true, y_prob):

    fpr, tpr, _ = roc_curve(y_true, y_prob)
    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, label='ROC curve')
    plt.plot([0, 1], [0, 1], 'k--', label='Chance level')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC) Curve')
    plt.legend()
    plt.grid()
    plt.show()



# this is the main function thats called when we run the script

def main():
    # Load data
    # Ingore my path and variable names, this was just for me to test the code
    df = pd.read_excel('/Users/user/Documents/MISTIE/MISTIE_stats/surgery_linear_regression_0.xlsx')  

    # this is removing any missing values, dont include if you dont have any missing values
    df = df.dropna(subset=['age_at_consent', 'Log ICH volume', "diagct_ivh_volume", "treatment_group", "Overlap Haematoma", 'Tract Interruption', 'added_nihss_7', 'NIHSS extent binary' ])

    # Whatever you decide to include
    input_features = ['age_at_consent', 'added_nihss_7', "diagct_ivh_volume", "treatment_group", "Overlap Haematoma", 'Tract Interruption']  # Change this to your features
    # Change this to amyloid pos/neg
    target_column = 'NIHSS extent binary'  

    X = df[input_features]
    y = df[target_column]

    # Fit model on full data and save it
    classifier = Pipeline([
        ('scaler', StandardScaler()),
        ('logreg', LogisticRegression(solver='lbfgs', max_iter=1000))
    ])
    classifier.fit(X, y)
    dump(classifier, 'logreg_loocv_model.joblib') # Change the pathname as needed
    print('Trained model saved!')

    # Calling the LOOCV evaluation function
    results, y_true, y_prob, y_pred = evaluate_logistic_loocv(X, y)
    # I'm just outputting the results to the console, probably worth saving to an excell file 
    print(results)
    # Calling the ROC curve plotting function
    plot_roc_curve(y_true, y_prob)

if __name__ == "__main__":
    main()