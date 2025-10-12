# ------------------ Imports ------------------
from fastapi import FastAPI, UploadFile, File, HTTPException, Header
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from ultralytics import YOLO
import shutil
import os

# ------------------ API Key ------------------
API_KEY = "guardianx-secret"  # Change this if you want a different secret

# ------------------ FastAPI App ------------------
app = FastAPI(title="GuardianX PPE Detection")

# ------------------ CORS Middleware ------------------
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # For testing; later replace * with frontend IP/URL
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ------------------ Load YOLO Model ------------------
model = YOLO(r"runs\detect\train4\weights\best.pt")  # Update path if needed

# ------------------ Health Endpoint ------------------
@app.get("/health")
def health_check():
    return {"status": "OK"}

# ------------------ PPE Detection Endpoint ------------------
@app.post("/v1/detect")
async def detect_ppe(file: UploadFile = File(...), x_api_key: str = Header(None)):
    # 1️⃣ Check API key
    if x_api_key != API_KEY:
        return JSONResponse(status_code=401, content={"detail": "Unauthorized"})

    # 2️⃣ Save uploaded image temporarily
    temp_image_path = f"temp_{file.filename}"
    with open(temp_image_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    # 3️⃣ Run YOLO detection
    results = model(temp_image_path)
    detected = [model.names[int(box.cls)] for r in results for box in r.boxes]

    # 4️⃣ PPE compliance logic
    helmet = "Helmet" in detected
    vest = "safety vest" in detected
    person = "people" in detected or "Person" in detected
    without = "without" in detected

    # 5️⃣ Prepare JSON response
    response = {
        "Person": "✅" if person else "❌",
        "Helmet": "✅" if helmet else "❌",
        "Safety Vest": "✅" if vest else "❌",
        "Without PPE": "⚠️" if without else "✅ Safe",
        "Detected Classes": detected
    }

    # 6️⃣ Save annotated image
    annotated_path = f"annotated_{file.filename}"
    results[0].plot(annotated_path)

    # 7️⃣ Remove temporary upload
    os.remove(temp_image_path)

    return JSONResponse(content=response)
