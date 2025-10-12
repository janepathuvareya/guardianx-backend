from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from ultralytics import YOLO
import shutil
import os

# API key for authentication
API_KEY = "guardianx-secret"

# Initialize FastAPI app
app = FastAPI(title="GuardianX PPE Detection")

# Enable CORS for frontend testing
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Replace "*" with your frontend URL in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load the trained YOLOv8 model (forward slashes!)
model = YOLO("runs/detect/train4/weights/best.pt")

# Health check endpoint
@app.get("/health")
def health_check():
    return {"status": "OK"}

# PPE detection endpoint
@app.post("/v1/detect")
async def detect_ppe(file: UploadFile = File(...), x_api_key: str = None):
    # Check API key
    if x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid API Key")

    # Save uploaded image temporarily
    temp_image_path = f"temp_{file.filename}"
    with open(temp_image_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    # Run YOLO detection
    results = model(temp_image_path)
    detected = [model.names[int(box.cls)] for r in results for box in r.boxes]

    # PPE compliance logic
    helmet = "Helmet" in detected
    vest = "safety vest" in detected
    person = "Person" in detected or "people" in detected
    without = "without" in detected

    # Prepare JSON response
    response = {
        "Person": "✅" if person else "❌",
        "Helmet": "✅" if helmet else "❌",
        "Safety Vest": "✅" if vest else "❌",
        "Without PPE": "⚠️" if without else "✅ Safe",
        "Detected Classes": detected
    }

    # Save annotated image
    annotated_path = f"annotated_{file.filename}"
    results[0].plot(annotated_path)

    # Remove temporary upload
    os.remove(temp_image_path)

    return JSONResponse(content=response)
