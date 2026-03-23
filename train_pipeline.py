# 727823tuam010
import argparse, os, pickle, time
import pandas as pd
from datetime import datetime
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, accuracy_score

print(f"Roll No: 727823tuam010 | Timestamp: {datetime.now()}")
print("STAGE 2: Model Training Started")

parser = argparse.ArgumentParser()
parser.add_argument("--input_path",  type=str)
parser.add_argument("--output_path", type=str)
args = parser.parse_args()

df = pd.read_csv(os.path.join(args.input_path, "genomic_clean.csv"))
X  = df.drop(columns=['impact_encoded'])
y  = df['impact_encoded']

print(f"Loaded data shape : {df.shape}")
print(f"Features          : {list(X.columns)}")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"Train size : {X_train.shape[0]} | Test size : {X_test.shape[0]}")

start = time.time()
model = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1)
model.fit(X_train, y_train)
training_time = round(time.time()-start, 4)
print(f"Training time: {training_time}s")

y_pred = model.predict(X_test)
print(f"F1 Score : {round(f1_score(y_test, y_pred, average='weighted'),4)}")
print(f"Accuracy : {round(accuracy_score(y_test, y_pred),4)}")

os.makedirs(args.output_path, exist_ok=True)
pickle.dump(model, open(os.path.join(args.output_path, "model.pkl"), "wb"))
X_test.to_csv(os.path.join(args.output_path, "X_test.csv"), index=False)
y_test.to_csv(os.path.join(args.output_path, "y_test.csv"), index=False)
print(f"Model saved successfully!")
print(f"Roll No: 727823tuam010 | Stage 2 COMPLETE | {datetime.now()}")
