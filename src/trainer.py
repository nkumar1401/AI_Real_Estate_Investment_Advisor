# src/trainer.py
import numpy as np
import mlflow
import mlflow.sklearn
import pickle
import time
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, accuracy_score, f1_score
from xgboost import XGBRegressor, XGBClassifier
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier, GradientBoostingRegressor, GradientBoostingClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from src.config import ARTIFACT_PATH, FEATURES

class ModelTrainer:
    def __init__(self, df, le_dict):
        self.df = df
        self.le_dict = le_dict
        self.scaler = StandardScaler()

    def train_and_log(self):
        # 1. Feature Selection
        X = self.df[FEATURES]
        y_reg = self.df['Future_Price_5Y']
        y_clf = self.df['Is_Good_Investment']

        # 2. THE SPLIT (Post-Scaling Strategy)
        # We split first so the test set is completely isolated
        X_train, X_test, y_train_r, y_test_r = train_test_split(X, y_reg, test_size=0.2, random_state=42)
        _, _, y_train_c, y_test_c = train_test_split(X, y_clf, test_size=0.2, random_state=42)

        # 3. THE SCALING (Leakage-Proof)
        # fit_transform ONLY on training data
        X_train_scaled = self.scaler.fit_transform(X_train)
        # transform ONLY on test data (no fitting here!)
        X_test_scaled = self.scaler.transform(X_test)

        

        # 4. Model Definitions
        reg_models = {
            "XGBoost": XGBRegressor(n_estimators=100, learning_rate=0.1),
            "RandomForest": RandomForestRegressor(n_estimators=100),
            "DecisionTree": DecisionTreeRegressor(),
            "GradientBoost": GradientBoostingRegressor(),
            "LinearRegression": LinearRegression()

        }
        
        clf_models = {
            "XGBoost": XGBClassifier(),
            "DecisionTree": DecisionTreeClassifier(),
            "RandomForest": RandomForestClassifier(n_estimators=100),
            "GradientBoost": GradientBoostingClassifier(),
            "LogisticReg": LogisticRegression()
        }

        # 5. Training & Evaluation
        best_reg_score, best_reg_model, best_reg_name = -np.inf, None, ""
        best_clf_score, best_clf_model, best_clf_name = -np.inf, None, ""

        print("[2/3] Evaluating Regression Models (Leakage-Proof)...")
        for name, model in reg_models.items():
            with mlflow.start_run(run_name=f"Reg_{name}"):
                start = time.time()
                
                # Cross-Validation on scaled training data
                cv_scores = cross_val_score(model, X_train_scaled, y_train_r, cv=3)
                
                model.fit(X_train_scaled, y_train_r)
                test_score = r2_score(y_test_r, model.predict(X_test_scaled))
                
                mlflow.log_params(model.get_params())
                mlflow.log_metric("R2_Test", test_score)
                mlflow.log_metric("Latency", time.time() - start)
                mlflow.sklearn.log_model(model, name)
                
                if test_score > best_reg_score:
                    best_reg_score, best_reg_model, best_reg_name = test_score, model, name

        print(f"🥇 Best Regressor: {best_reg_name}")
        print(f"🥇 Best Regressor: {best_reg_name}")


        print("[3/3] Evaluating Classification Models...")
        for name, model in clf_models.items():
            with mlflow.start_run(run_name=f"Clf_{name}"):
                model.fit(X_train_scaled, y_train_c)
                acc = accuracy_score(y_test_c, model.predict(X_test_scaled))
                
                mlflow.log_metric("Accuracy", acc)
                if acc > best_clf_score:
                    best_clf_score, best_clf_model, best_clf_name = acc, model, name

        # 6. Final Export
        print(f"📦 Saving artifacts to {ARTIFACT_PATH}...")
        with open(ARTIFACT_PATH, 'wb') as f:
            pickle.dump({
                'scaler': self.scaler,  # This scaler now contains the rules from X_train
                'encoders': self.le_dict,
                'reg': best_reg_model,
                'clf': best_clf_model,
                'features': FEATURES
            }, f)