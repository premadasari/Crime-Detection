"# Crime-Detection"  
import numpy as np # linear algebra
import pandas as pd # data processing, CSV file
import pandas as pd
import numpy as np
from tkinter import Tk, Label, Button, Entry, messagebox, Frame
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor
import joblib # Import joblib for saving/loading models
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
data = pd.read_csv('Dataset.csv')
data.sample(4)
data.isna().sum()
data.duplicated().sum()
most_crimes_states = data['STATE/UT'].value_counts().head(10)
values = most_crimes_states.values
index = most_crimes_states.index
important_features = [
 "MURDER",
 "ATTEMPT TO MURDER",
 "RAPE",
 "KIDNAPPING & ABDUCTION",
 "ROBBERY",
 "THEFT",
 "HURT/GREVIOUS HURT",
 "DOWRY DEATHS",
 "CRUELTY BY HUSBAND OR HIS RELATIVES",
 "CAUSING DEATH BY NEGLIGENCE",
 "OTHER IPC CRIMES"]
plt.figure(figsize=(18,6))
plt.bar(index,values,label='Crimes')
plt.xlabel('States')
plt.ylabel('Crimes comitted')
plt.title('States with Most Crimes')
plt.legend()
plt.show()
peaceful_states = data['STATE/UT'].value_counts().tail(10)
peaceful_states_values = peaceful_states.values
peaceful_states_index = peaceful_states.index
plt.figure(figsize=(18,6))
plt.bar(peaceful_states_index,peaceful_states_values,label='Crimes')
plt.xlabel('States')
plt.ylabel('Crimes comitted')
plt.title('Peaceful States')
plt.legend()
plt.show()
# Grouping data by 'YEAR' and calculating the mean of 'TOTAL IPC CRIMES'
state = data.groupby('YEAR')['TOTAL IPC CRIMES'].mean()
# Plotting the line chart
plt.figure(figsize=(15, 8))
plt.plot(state.index, state.values, marker='o', color='blue', linestyle='-', linewidth=2)
# Customizing the chart
plt.title('Trend of TOTAL IPC CRIMES in India Over the Years', fontsize=16)
plt.xlabel('Year', fontsize=14)
plt.ylabel('Total IPC Crimes (Mean)', fontsize=14)
plt.grid(alpha=0.5)
plt.xticks(state.index, rotation=45)
plt.tight_layout()
plt.show()
crime_totals = data[['MURDER', 'RAPE', 'KIDNAPPING & ABDUCTION', 'ROBBERY', 
'BURGLARY', 'THEFT']].sum()
# Create a pie chart
plt.figure(figsize=(10, 8))
plt.pie(crime_totals.values, labels=crime_totals.index, autopct='%1.1f%%')
plt.title('Proportion of Crimes by Type')
plt.show()
# Group the data by state/union territory and sum the total number of IPC crimes
state_totals = data.groupby('STATE/UT')['TOTAL IPC CRIMES'].sum()
# Create a bar chart
plt.figure(figsize=(15, 10))
plt.bar(state_totals.index, state_totals.values)
plt.xticks(rotation=90)
plt.xlabel('State/Union Territory')
plt.ylabel('Total IPC Crimes')
plt.title('Total IPC Crimes by State/Union Territory')
plt.show()
from sklearn.preprocessing import LabelEncoder
# Encode categorical variables
label_encoder_state = LabelEncoder()
label_encoder_district = LabelEncoder()
data['State'] = label_encoder_state.fit_transform(data['STATE/UT'])
data['District'] = label_encoder_district.fit_transform(data['DISTRICT'])
# Drop any rows with missing values (if any remain after earlier preprocessing)
data.dropna(inplace=True)
# Select the features and target variable
features = ['State', 'District', 'YEAR']
target = 'TOTAL IPC CRIMES'
X = data[features]
y = data[target]
# Split the dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
# Display the shapes of the datasets
print(f"Training set shape: {X_train.shape}")
print(f"Testing set shape: {X_test.shape}")
# Train a Random Forest Regressor
# Initialize the model
rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
# Train the model on the training data
rf_model.fit(X_train, y_train)
# Make predictions on the test data
y_pred = rf_model.predict(X_test)
# Evaluate the model's performance
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
r2 = r2_score(y_test, y_pred)
print(f"R-squared Score: {r2}")
# Plotting actual vs predicted values
plt.figure(figsize=(10, 6))
plt.scatter(range(len(y_test)), y_test, label='Actual', alpha=0.7)
plt.scatter(range(len(y_pred)), y_pred, label='Predicted', alpha=0.7)
plt.xlabel('Samples')
plt.ylabel('Total IPC Crimes')
plt.title('Actual vs Predicted Total IPC Crimes')
plt.legend()
plt.show()
# Normalize the state and district values in the dataset for comparison
state_classes = [state.lower().strip() for state in label_encoder_state.classes_]
district_classes = [district.lower().strip() for district in label_encoder_district.classes_]
# User input for forecast
state_input = input("Enter the State/UT: ").strip().lower()
district_input = input("Enter the District: ").strip().lower()
year_input = int(input("Enter the Year: "))
try:
 # Find matching state and district
 if state_input not in state_classes:
 raise ValueError(f"The entered State '{state_input}' is not in the dataset.")
 if district_input not in district_classes:
 raise ValueError(f"The entered District '{district_input}' is not in the dataset.")
 # Get the encoded values
 state_encoded = label_encoder_state.transform(
 [label_encoder_state.classes_[state_classes.index(state_input)]]
 )[0]
 district_encoded = label_encoder_district.transform(
 [label_encoder_district.classes_[district_classes.index(district_input)]]
 )[0]
 # Create a DataFrame for the input
 new_data = pd.DataFrame({
 'State': [state_encoded],
 'District': [district_encoded],
 'YEAR': [year_input]
 })
 # Forecast the Total IPC Crimes
 forecast = rf_model.predict(new_data)
 forecast = int(round(forecast[0])) # Convert the forecast to an integer
 print(f"Forecasted Total IPC Crimes for {state_input.title()}, {district_input.title()} in {year_input}: 
{forecast}")
 # Classify the safety based on the forecasted IPC Crimes
 if forecast > 30000:
 safety_status = "Not Safe City"
 elif 15000 <= forecast <= 30000:
 safety_status = "Medium Safe City"
 else:
 safety_status = "Safest City"
 print(f"Safety Status: {safety_status}")
except ValueError as e:
 print(f"Error: {e}")
 print("Ensure the entered State and District names match those in the dataset.")
