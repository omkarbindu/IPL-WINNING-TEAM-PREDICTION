# Importing necessary libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import LabelEncoder

# Load the dataset (replace with your actual file)
data = pd.read_csv('matches.csv')

# Inspect the first few rows of the data
print(data.head())

# Data Preprocessing
# Handling missing values - replace missing values with 0 or another strategy
data = data.fillna(0)

# Encode categorical variables like team names and toss winner using LabelEncoder
label_encoder = LabelEncoder()
data['team1'] = label_encoder.fit_transform(data['team1'])
data['team2'] = label_encoder.fit_transform(data['team2'])
data['toss_winner'] = label_encoder.fit_transform(data['toss_winner'])
data['match_winner'] = label_encoder.fit_transform(data['match_winner'])  # Target variable

# Display the data types of columns to ensure proper encoding
print(data.dtypes)

# Define feature columns (X) and target variable (y)
X = data[['team1', 'team2', 'toss_winner', 'venue', 'batting_first_runs', 'bowling_first_wickets']]  # Features
y = data['match_winner']  # Target: match winner

# Check if all columns are numerical (one-hot encoding for 'venue' if it's categorical)
X['venue'] = label_encoder.fit_transform(X['venue'])

# Splitting the data into training and testing sets (80-20 split)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Initialize the Random Forest model
model = RandomForestClassifier(n_estimators=100, random_state=42)

# Train the model on the training data
model.fit(X_train, y_train)

# Make predictions on the test set
y_pred = model.predict(X_test)

# Evaluate the model's accuracy
accuracy = accuracy_score(y_test, y_pred)
print(f"Model Accuracy: {accuracy * 100:.2f}%")

# Example: Predict the winner for a new match
# Here, we're assuming team1 = 1, team2 = 2, toss_winner = 1, and a few match stats.
new_match = [[1, 2, 1, 3, 150, 5]]  # Replace with actual values from a real match
# Predict the winning team
prediction = model.predict(new_match)
predicted_team = label_encoder.inverse_transform(prediction)

# Output the predicted winning team
print(f"The predicted winning team is: {predicted_team[0]}")

# Save the model if you want to reuse it
import joblib
joblib.dump(model, 'ipl_winning_team_predictor.pkl')
