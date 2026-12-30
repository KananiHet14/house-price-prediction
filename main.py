import joblib
import io
import os
import pandas as pd
from fastapi import FastAPI, Form , HTTPException , UploadFile , File
from fastapi.responses import StreamingResponse
from pydantic import BaseModel , Field
import re

app = FastAPI()

model = joblib.load("models/house_model.joblib")
features = joblib.load("models/house_feature.joblib")
# predictions are always saved in this folder (next to main.py)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_FOLDER = os.path.join(BASE_DIR, "saved_predictions")

# input schema
class HouseFeatures(BaseModel):
    MedInc:     float = Field(gt=0,   description="Median income of the block group (in $10,000s)")
    HouseAge:   float = Field(ge=0,   description="Average age of houses in the block group")
    AveRooms:   float = Field(gt=0,   description="Average number of rooms per household")
    AveBedrms:  float = Field(gt=0,   description="Average number of bedrooms per household")
    Population: float = Field(gt=0,   description="Total population of the block group")
    AveOccup:   float = Field(gt=0,   description="Average number of people per household")
    Latitude:   float = Field(ge=32,  le=42,   description="Latitude of the block group")
    Longitude:  float = Field(ge=-125, le=-114, description="Longitude of the block group")

# home
@app.get("/")
def home():
    return {
        "message" : "california house prediction API",
        "status" : "running",
        "endpoint" : "send POST request to /predict"
    }

@app.get("/health")
def health():
        return {
             "status" : "running",
             "model" : "RandomForestRegressor",
             "features" : features,
             "avg_error" : "$32,773"
        }

#prediction
@app.post("/predict")
def predict(house:HouseFeatures):
    try:
          input_data = pd.DataFrame([{
               "MedInc": house.MedInc,
               "HouseAge":house.HouseAge, 
               "AveRooms":house.AveRooms,   
               "AveBedrms":house.AveBedrms,  
               "Population":house.Population, 
               "AveOccup":house.AveOccup,  
               "Latitude":house.Latitude,  
               "Longitude":house.Longitude  
          }])

          predicted = model.predict(input)[0]
          price_usd = predicted * 100000

          return {
               "predicted_price" : f"${price_usd:,.0f}",
               "predicted_price_short" :f"${predicted:.2f}",
               "fidence_range":f"${price_usd - 32773:,.0f} to ${price_usd + 32773:,.0f}"
          }
    except Exception as e:
         raise HTTPException(
              status_code="500",
              detail=f"prediction failed : {str(e)}"
         ) 


@app.post("/predict-file")
async def predict_file(
    file: UploadFile = File(...),          # file upload required
    file_name: str = Form("predictions"),  # name for the saved file
):
    if not file.filename.endswith(".csv"):
        raise HTTPException(
            status_code=400,
            detail="please upload a CSV file only"
        )

    contents = await file.read()
    df = pd.read_csv(io.BytesIO(contents))  # Fixed: read_csv instead of DataFrame

    required_columns = [
        'MedInc', 'HouseAge', 'AveRooms', 'AveBedrms',
        'Population', 'AveOccup', 'Latitude', 'Longitude'
    ]

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise HTTPException(
            status_code=400,
            detail=f"these columns are missing {missing_columns} from your file"
        )

    if len(df) == 0:
        raise HTTPException(
            status_code=400,
            detail="uploaded file has no data rows"
        )

    # clean the name so it can never point outside the folder
    name = file_name.strip()
    if name.lower().endswith(".csv"):
        name = name[:-4]
    name = re.sub(r"[^\w\- ]", "_", name).strip()
    if not name:
        raise HTTPException(
            status_code=400,
            detail="please write a valid file name"
        )

    try:
        predictions = model.predict(df[required_columns])
        df["predicted_price_usd"] = [f"${val * 100000:,.0f}" for val in predictions]

        # create the folder if it doesn't exist
        os.makedirs(OUTPUT_FOLDER, exist_ok=True)

        # never overwrite an old file: name.csv, name_1.csv, name_2.csv ...
        file_path = os.path.join(OUTPUT_FOLDER, f"{name}.csv")
        count = 1
        while os.path.exists(file_path):
            file_path = os.path.join(OUTPUT_FOLDER, f"{name}_{count}.csv")
            count += 1

        df.to_csv(file_path, index=False)

        # send only a message back, so nothing goes to Downloads
        return {
            "message": "predictions saved",
            "file_name": os.path.basename(file_path),
            "saved_path": file_path,
            "rows": len(df)
        }
    except Exception as e:
        raise HTTPException(
            status_code=400,
            detail=f"Prediction failed: {str(e)}"
        )

