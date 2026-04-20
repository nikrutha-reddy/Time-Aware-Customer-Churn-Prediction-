import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
import pickle

# Simulate a telecom churn dataset
np.random.seed(42)
n = 1000

data = pd.DataFrame({
    'tenure': np.random.randint(1, 72, n),
    'monthly_charges': np.round(np.random.uniform(20, 120, n), 2),
    'total_charges': np.round(np.random.uniform(100, 8000, n), 2),
    'contract': np.random.choice(['Month-to-month', 'One year', 'Two year'], n),
    'payment_method': np.random.choice(['Electronic check', 'Mailed check', 'Bank transfer', 'Credit card'], n),
    'internet_service': np.random.choice(['DSL', 'Fiber optic', 'No'], n),
})

# Simulate churn: higher for short tenure, month-to-month, high charges
churn_prob = (
    (data['tenure'] < 12).astype(int) * 0.4 +
    (data['contract'] == 'Month-to-month').astype(int) * 0.3 +
    (data['monthly_charges'] > 80).astype(int) * 0.2 +
    np.random.uniform(0, 0.1, n)
)
data['churn'] = (churn_prob > 0.5).astype(int)

# Encode categoricals
le = LabelEncoder()
data['contract_enc'] = le.fit_transform(data['contract'])
data['payment_enc'] = le.fit_transform(data['payment_method'])
data['internet_enc'] = le.fit_transform(data['internet_service'])

# Feature matrix
X = data[['tenure', 'monthly_charges', 'total_charges', 'contract_enc', 'payment_enc', 'internet_enc']]
y = data['churn']

# Train
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X, y)

# Save model and encoders
encoders = {
    'contract': {'Month-to-month': 0, 'One year': 1, 'Two year': 2},
    'payment_method': {'Bank transfer': 0, 'Credit card': 1, 'Electronic check': 2, 'Mailed check': 3},
    'internet_service': {'DSL': 0, 'Fiber optic': 1, 'No': 2},
}

with open('model.pkl', 'wb') as f:
    pickle.dump({'model': model, 'encoders': encoders}, f)

print("Model saved to model.pkl")
print(f"Training accuracy: {model.score(X, y):.2%}")