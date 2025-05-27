from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, mean_squared_error
import joblib
import os

class ModelWrapper:
    def __init__(self, model_type='classification'):
        self.model_type = model_type
        if model_type == 'classification':
            self.model = LogisticRegression(max_iter=5000, random_state=42)
        else:
            self.model = LinearRegression()
            
    def fit(self, X, y):
        self.model.fit(X, y)
        
    def predict(self, X):
        return self.model.predict(X)
    
    def predict_proba(self, X):
        if hasattr(self.model, 'predict_proba'):
            return self.model.predict_proba(X)
        return None

    def evaluate(self, X, y):
        preds = self.predict(X)
        if self.model_type == 'classification':
            return accuracy_score(y, preds)
        else:
            return mean_squared_error(y, preds)
