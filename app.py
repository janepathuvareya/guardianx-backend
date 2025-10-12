# app.py
import os
import io
import requests
from fastapi import FastAPI, UploadFile, File, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
from ultralytics import YOLO

# -----------------------------
# CONFIGURATION
# -----------------------------
API_KEY = os.getenv("API_KEY", "your_default_api_key")  # Use Render environment variable for security
MODEL_URL = "https://drive.google.com/uc?export=download&id=1ptBaGI4y1XJ0yb1em8Takwv-aXRCe3S_"  # replace with your cloud storage link
MODEL_PATH = "best.pt"

# -----------------------------
# INITIALIZE APP
# -----------------------------
app = FastAPI(title="GuardianX PPE Detection API")

# CORS for frontend integration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # or your frontend URL
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# -----------------------------
# DOWNLOAD MODEL IF NOT PRESENT
# -----------------------------
if not os.path.exists(MODEL_PATH):
    print("Downloading YOLO model...")
    r = requests.get(MODEL_URL, stream=True)
    r.raise_for_status()
    with open(MODEL_PATH, "wb") as f:
        for chunk in r.iter_content(chunk_size=8192):
            f.write(chunk)
    print("Model downloaded successfully.")

# -----------------------------
# LOAD MODEL
# -----------------------------
model = YOLO(MODEL_PATH)

# -----------------------------
# HELPER FUNCTION: API KEY VERIFICATION
# -----------------------------
def verify_api_key(x_api_key: str = Header(...)):
    if x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Unauthorized")

# -----------------------------
# ROUTES
# -----------------------------
@app.get("/health")
async def health():
    return {"status": "ok"}

@app.post("/v1/detect")
async def detect(file: UploadFile = File(...), x_api_key: str = Header(...)):
    # Check API key
    verify_api_key(x_api_key)

    # Read image
    try:
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert("RGB")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid image: {e}")

    # Run detection
    results = model(image)  # Returns YOLO result object
    detections = []

    # Extract detections
    for result in results:
        for box in result.boxes.xyxy.tolist():  # x1, y1, x2, y2
            detections.append({
                "bbox": box,
                "confidence": float(result.boxes.conf[0]),
                "class": model.names[int(result.boxes.cls[0])]
            })

    return {"detections": detections}

# -----------------------------
# RUN APP
# -----------------------------
# For Render, no need for uvicorn.run; Render handles this automatically
# If running locally: uvicorn app:app --host 0.0.0.0 --port 8000
