import joblib
import io
import os
import pandas as pd
from fastapi import FastAPI , HTTPException , UploadFile , File
from fastapi.responses import StreamingResponse
from pydantic import BaseModel , Field

app = FastAPI()

model = joblib.load("models/house_model.joblib")
features = joblib.load("models/house_feature.joblib")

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
async def predict_file(file: UploadFile = File(...)):  # file upload required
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

    try:
        predictions = model.predict(df[required_columns])
        df["predicted_price_usd"] = [f"${val * 100000:,.0f}" for val in predictions]

        # 1. Create your custom folder if it doesn't exist
        output_folder = "saved_predictions"
        os.makedirs(output_folder, exist_ok=True)

        # 2. Save the CSV directly into that folder
        file_path = os.path.join(output_folder, "predictions.csv")
        df.to_csv(file_path, index=False)

        # 3. Still return the file for Swagger UI download
        output = df.to_csv(index=False)
        return StreamingResponse(
            io.StringIO(output),
            media_type="text/csv",
            headers={"Content-Disposition": "attachment; filename=predictions.csv"}
        )
    except Exception as e:
        raise HTTPException(
            status_code=400,
            detail=f"Prediction failed: {str(e)}"
        )

