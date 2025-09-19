from flask import Flask, request, render_template 
 
import math
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
import xgboost as xgb

# Function to load data
def load_data():
    crp_data = pd.read_excel(r"C:\\Users\\webze\\OneDrive\\Desktop\\projectcrime\\Crime-Rate-Prediction-main\\Dataset\\crp.xlsx")
    new_data = pd.read_excel(r"C:\\Users\\webze\\OneDrive\\Desktop\\projectcrime\\Crime-Rate-Prediction-main\\Dataset\\new_dataset.xlsx")
    
    return crp_data, new_data

# Preprocessing function
def preprocess_data(crp_data, new_data):
    # Handle missing values if any
    crp_data = crp_data.fillna(0)
    new_data = new_data.fillna(0)
    print(crp_data.columns)
    print(new_data.columns)

   
    # Merge datasets if necessary
    merged_data = pd.merge(crp_data, new_data, how='left', on='Year')
    merged_data.fillna(0, inplace=True)
    # Feature selection (Assume we know which columns are important)
    X = merged_data.drop(columns=['Crime Rate', 'City','Year'])
    y = merged_data['Crime Rate']

    return X, y

# Model training
def train_model(X, y):
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Using XGBoost or RandomForest for prediction
    model = xgb.XGBRegressor(objective='reg:squarederror', n_estimators=100)
    model.fit(X_train, y_train)

    # Predictions
    y_pred = model.predict(X_test)

    # Evaluate
    mse = mean_squared_error(y_test, y_pred)
    print(f'Mean Squared Error: {mse}')

    return model

# Prediction function
def predict(model, new_data):
    # Assuming new_data contains the same features as used in training
    predictions = model.predict(new_data)
    return predictions
 

def index (): 
    return render_template ("index.html") 
 
 

def predict_result (): 
    
    city_names = { '0': 'Ahmedabad', '1': 'Bengaluru', '2': 'Chennai', '3': 'Coimbatore', '4': 'Delhi', '5': 'Ghaziabad', '6': 'Hyderabad', '7': 'Indore', '8': 'Jaipur', '9': 'Kanpur', '10': 'Kochi', '11': 'Kolkata', '12': 'Kozhikode', '13': 'Lucknow', '14': 'Mumbai', '15': 'Nagpur', '16': 'Patna', '17': 'Pune', '18':'Surat'}
    
    crimes_names = { '0': 'Crime Committed by Juveniles', '1': 'Crime against SC', '2': 'Crime against ST', '3': 'Crime against Senior Citizen', '4': 'Crime against children', '5': 'Crime against women', '6': 'Cyber Crimes', '7': 'Economic Offences', '8': 'Kidnapping', '9':'Murder'}
    
    population = { '0': 63.50, '1': 85.00, '2': 87.00, '3': 21.50, '4': 163.10, '5': 23.60, '6': 77.50, '7': 21.70, '8': 30.70, '9': 29.20, '10': 21.20, '11': 141.10, '12': 20.30, '13': 29.00, '14': 184.10, '15': 25.00, '16': 20.50, '17': 50.50, '18':45.80}
    
    city_code = request.form["city"] 
    crime_code = request.form['crime'] 
    year = request.form['year'] 
    pop = population[city_code] 

    # Here increasing / decreasing the population as per the year.
    # Assuming that the population growth rate is 1% per year.
    year_diff = int(year) - 2011;
    pop = pop + 0.01*year_diff*pop

    
    crime_rate = model.predict ([[year, city_code, pop, crime_code]])[0] 
    
    city_name = city_names[city_code] 
    
    crime_type =  crimes_names[crime_code] 
    
    if crime_rate <= 1:
        crime_status = "Very Low Crime Area" 
    elif crime_rate <= 5:
        crime_status = "Low Crime Area"
    elif crime_rate <= 15:
        crime_status = "High Crime Area"
    else:
        crime_status = "Very High Crime Area" 
     
    cases = math.ceil(crime_rate * pop)
    
    return render_template('result.html', city_name=city_name, crime_type=crime_type, year=year, crime_status=crime_status, crime_rate=crime_rate, cases=cases, population=pop)

if __name__ == '__main__': 
        #app.run(debug = False)
    '''   crp_data, new_data = load_data()
 
    # Preprocess data
      X, y = preprocess_data(crp_data, new_data)

    # Train model
      model = train_model(X, y)

    # Make predictions on new data (or any other dataset)
      predictions = predict(model, X)  # Example of predicting on the same dataset

    # Output predictions
      print("Predictions:", predictions)
    '''
    