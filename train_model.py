z# Import libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import pickle

# Load dataset
data = pd.read_csv("indian_air_quality_large_dataset.csv")

# Show dataset info (for debugging)
print("Dataset Columns:", data.columns)
print(data.head())

# Features (input values)
X = data[['PM2.5','PM10','NO2','SO2','CO','O3']]

# Target (output prediction)
y = data['AQI']

# Split dataset into training and testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Create Random Forest model
model = RandomForestClassifier(n_estimators=100, random_state=42)

# Train model
model.fit(X_train, y_train)

# Make predictions
y_pred = model.predict(X_test)

# Check accuracy
accuracy = accuracy_score(y_test, y_pred)
print("Model Accuracy:", accuracy)

# Save trained model
with open("air_quality_model.pkl", "wb") as f:
    pickle.dump(model, f)

print("Model trained and saved successfully!")