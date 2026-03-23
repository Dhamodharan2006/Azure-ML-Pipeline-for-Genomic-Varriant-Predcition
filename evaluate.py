# 727823tuam010
import argparse, os, pickle
import pandas as pd
from datetime import datetime
from sklearn.metrics import (
    f1_score, accuracy_score,
    precision_score, recall_score,
    classification_report, confusion_matrix
)

print(f"Roll No: 727823tuam010 | Timestamp: {datetime.now()}")
print("STAGE 3: Evaluation Started")

parser = argparse.ArgumentParser()
parser.add_argument("--input_path", type=str)
args = parser.parse_args()

model  = pickle.load(open(os.path.join(args.input_path, "model.pkl"), "rb"))
X_test = pd.read_csv(os.path.join(args.input_path, "X_test.csv"))
y_test = pd.read_csv(os.path.join(args.input_path, "y_test.csv")).squeeze()

y_pred = model.predict(X_test)

print("=" * 50)
print("EVALUATION RESULTS")
print("=" * 50)
print(f"F1 Score  (weighted) : {round(f1_score(y_test, y_pred, average='weighted'),4)}")
print(f"Accuracy             : {round(accuracy_score(y_test, y_pred),4)}")
print(f"Precision (weighted) : {round(precision_score(y_test, y_pred, average='weighted', zero_division=0),4)}")
print(f"Recall    (weighted) : {round(recall_score(y_test, y_pred, average='weighted', zero_division=0),4)}")

print("\nPer-Class Report:")
print(classification_report(y_test, y_pred,
      target_names=['MODIFIER','LOW','MODERATE','HIGH'], zero_division=0))

print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

feat_df = pd.DataFrame({
    'feature': X_test.columns,
    'importance': model.feature_importances_
}).sort_values('importance', ascending=False)
print("\nTop 5 Important Features:")
print(feat_df.head(5).to_string(index=False))

print("=" * 50)
print(f"Roll No: 727823tuam010 | Stage 3 COMPLETE | {datetime.now()}")
print("Pipeline Finished Successfully!")
print("=" * 50)
