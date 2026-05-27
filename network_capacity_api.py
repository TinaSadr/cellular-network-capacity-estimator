import pandas as pd
import numpy as np
import os
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score

# ==========================================
# 1. SETUP & CONFIGURATION
# ==========================================

app = FastAPI(
    title="Cellular Network Optimizer API",
    description="CRUD for Network Data & ML Capacity Prediction",
    version="1.0"
)

# Allow the HTML file to communicate with this Python server
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ==========================================
# 2. DATA MODELS
# ==========================================

class NetworkRecord(BaseModel):
    id: Optional[int] = None
    PCell_RSRP_1: float
    PCell_RSRQ_1: float
    PCell_SNR_1: float
    PCell_RSSI_1: float
    PCell_Downlink_TB_Size: float

class PredictionRequest(BaseModel):
    PCell_RSRP_1: float
    PCell_RSRQ_1: float
    PCell_SNR_1: float
    PCell_RSSI_1: float

# ==========================================
# 3. CORE SERVICES
# ==========================================

class DataService:
    def __init__(self):
        self.db: List[dict] = []
        # List of places to look for the file to prevent errors
        self.possible_paths = [
            "cellular_dataframe.csv",
            r"C:\Users\ASUS\Desktop\NetworkProject\cellular_dataframe.csv",
            r"C:\Users\ASUS\Downloads\cellular_dataframe.csv"
        ]
        self._initialize_data()

    def _initialize_data(self):
        """Tries to find the file; if it fails, it generates mock data for the video."""
        file_found = False
        for path in self.possible_paths:
            if os.path.exists(path):
                print(f"✅ File found at: {path}")
                self._load_csv(path)
                file_found = True
                break
        
        if not file_found:
            print("⚠️ File not found! Generating Mock Data so the app works...")
            self._generate_mock_data()

    def _load_csv(self, filename):
        try:
            df = pd.read_csv(filename, na_values='\\N')
            cols = ['PCell_RSRP_1', 'PCell_RSRQ_1', 'PCell_SNR_1', 'PCell_RSSI_1', 'PCell_Downlink_TB_Size']
            self.db = df[cols].dropna().to_dict(orient='records')
            for idx, record in enumerate(self.db):
                record['id'] = idx + 1
            print(f"✅ Data Loaded: {len(self.db)} records.")
        except Exception as e:
            print(f"❌ Error loading CSV: {e}")
            self._generate_mock_data()

    def _generate_mock_data(self):
        # Creates fake data so your video demo doesn't crash
        for i in range(1, 100):
            self.db.append({
                "id": i,
                "PCell_RSRP_1": np.random.uniform(-110, -60),
                "PCell_RSRQ_1": np.random.uniform(-20, -5),
                "PCell_SNR_1": np.random.uniform(0, 30),
                "PCell_RSSI_1": np.random.uniform(-90, -40),
                "PCell_Downlink_TB_Size": np.random.uniform(1000000, 8000000)
            })

    # --- CRUD Methods ---
    
    # MODIFIED: Added skip and limit logic
    def get_all(self, skip: int = 0, limit: Optional[int] = None): 
        """
        Returns records. 
        If limit is None, returns ALL records (used for ML training).
        If limit is set, returns a slice (used for API display).
        """
        if limit is None:
            return self.db
        return self.db[skip : skip + limit]

    def get_one(self, r_id): return next((r for r in self.db if r['id'] == r_id), None)
    
    def add(self, record: NetworkRecord):
        new_id = (max([r['id'] for r in self.db]) + 1) if self.db else 1
        entry = record.dict()
        entry['id'] = new_id
        self.db.append(entry)
        return entry

    def update(self, r_id, updates):
        for i, r in enumerate(self.db):
            if r['id'] == r_id:
                u_entry = updates.dict()
                u_entry['id'] = r_id
                self.db[i] = u_entry
                return u_entry
        return None

    def delete(self, r_id):
        for i, r in enumerate(self.db):
            if r['id'] == r_id:
                del self.db[i]
                return True
        return False

class MLService:
    def __init__(self):
        self.model = RandomForestRegressor(n_estimators=100, random_state=42)
        self.is_trained = False

    def train(self, data):
        if not data: return {"error": "No data"}
        df = pd.DataFrame(data)
        X = df[['PCell_RSRP_1', 'PCell_RSRQ_1', 'PCell_SNR_1', 'PCell_RSSI_1']]
        y = df['PCell_Downlink_TB_Size']
        self.model.fit(X, y)
        self.is_trained = True
        return {"status": "Trained", "samples": len(df)}

    def predict(self, req):
        if not self.is_trained: self.train(data_service.db)
        val = self.model.predict([[req.PCell_RSRP_1, req.PCell_RSRQ_1, req.PCell_SNR_1, req.PCell_RSSI_1]])[0]
        return val

# Initialize Services
data_service = DataService()
ml_service = MLService()

# ==========================================
# 4. ENDPOINTS
# ==========================================

@app.get("/")
def home():
    # 1. Define the exact path to your HTML file
    html_path = r"C:\Users\ASUS\Desktop\NetworkProject\index.html"
    
    # 2. Check if it exists and serve it
    if os.path.exists(html_path):
        return FileResponse(html_path)
    
    # 3. Fallback: Check local folder just in case
    elif os.path.exists("index.html"):
        return FileResponse("index.html")
        
    else:
        return {"error": f"Could not find index.html at {html_path}"}

# --- Section: CRUD Operations ---

# MODIFIED: Added skip=0 and limit=100 default values
@app.get("/dataset", response_model=List[NetworkRecord], tags=["Dataset CRUD"])
def read_dataset(skip: int = 0, limit: int = 100):
    """
    Retrieve all records in the dataset.
    Uses pagination (default 100 records) to prevent browser crashing.
    """
    return data_service.get_all(skip=skip, limit=limit)

@app.get("/dataset/{record_id}", response_model=NetworkRecord, tags=["Dataset CRUD"])
def read_record(record_id: int):
    """Retrieve a specific record by ID."""
    res = data_service.get_one(record_id)
    if not res:
        raise HTTPException(status_code=404, detail="Record not found")
    return res

@app.post("/dataset", response_model=NetworkRecord, tags=["Dataset CRUD"])
def create_record(record: NetworkRecord):
    """Add a new measurement record to the dataset."""
    return data_service.add(record)

@app.put("/dataset/{record_id}", response_model=NetworkRecord, tags=["Dataset CRUD"])
def update_record(record_id: int, record: NetworkRecord):
    """Update an existing record."""
    res = data_service.update(record_id, record)
    if not res:
        raise HTTPException(status_code=404, detail="Record not found")
    return res

@app.delete("/dataset/{record_id}", tags=["Dataset CRUD"])
def delete_record(record_id: int):
    """Remove a record from the dataset."""
    if data_service.delete(record_id):
        return {"message": "Record deleted successfully"}
    raise HTTPException(status_code=404, detail="Record not found")

# --- Section: ML Operations ---

@app.post("/train", tags=["Machine Learning"])
def train_model():
    """Trigger model training using the current dataset."""
    # MODIFIED: Explicitly ask for ALL data (limit=None) for training
    data = data_service.get_all(limit=None)
    return ml_service.train(data)

@app.post("/predict", tags=["Machine Learning"])
def predict_capacity(request: PredictionRequest):
    """
    Test/Validate model results. 
    Predicts Downlink Throughput (TB Size) based on radio parameters.
    """
    prediction = ml_service.predict(request)
    
    # Simple logic to classify the connection quality
    quality = "High Capacity" if prediction > 3500000 else "Low Capacity"
    
    return {
        "predicted_downlink_tb_size": prediction,
        "connection_quality": quality,
        "input_parameters": request
    }