from sklearn.datasets import fetch_california_housing
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error , r2_score
import pandas as pd
import joblib
import os


print("Lodaing Dataset....!")
data = fetch_california_housing()

indata = pd.DataFrame(data.data , columns = data.feature_names) #data that used for input
targeted_data = data.target #used to target the price

print(f"total records : {indata.shape[0]}")

indata_train , indata_test , targeted_data_train , targeted_data_test = train_test_split(
    indata , 
    targeted_data , 
    test_size = 0.2 , # 20% data used for testing , 80% training
    random_state = 42 # used for random sfl the data
) # for train and testing split work

# train a model
model = RandomForestRegressor(
    n_estimators = 100 , # make 100 tree of decision
    random_state = 42 
)

model.fit(indata_train , targeted_data_train)

target_data_prediction = model.predict(indata_test)
mae = mean_absolute_error(targeted_data_test , target_data_prediction)
r2score =  r2_score(targeted_data_test , target_data_prediction)

print(f"average error : ${mae * 100000:,.0f}") #convert the actual doller price

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODELS_DIR, exist_ok=True)

joblib.dump(model, os.path.join(MODELS_DIR, "house_model.joblib"))
joblib.dump(list(indata.columns), os.path.join(MODELS_DIR, "house_feature.joblib"))
