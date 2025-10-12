from fastapi import FastAPI, UploadFile, File, HTTPException, Header
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from ultralytics import YOLO
from PIL import Image
import shutil
import os
import io
import logging

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("guardianx")

# API key for authentication (keep secure in production)
API_KEY = "guardianx-secret"

app = FastAPI(title="GuardianX PPE Detection")

# Enable CORS for frontend testing (replace '*' with your frontend domain in production)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load YOLO model (ensure path is correct on your server)
model = YOLO("runs/detect/train4/weights/best.pt")

@app.get("/health")
def health_check():
    return {"status": "OK"}

@app.post("/v1/detect")
async def detect_ppe(
    file: UploadFile = File(...),
    x_api_key: str = Header(None, alias="x-api-key"),
):
    """
    Expects:
      - multipart/form-data field named "file"
      - header "x-api-key": <API_KEY>
    """

    # 1) API key check (case-sensitive value is compared)
    if x_api_key != API_KEY:
        logger.warning("Invalid API key attempt: %s", x_api_key)
        raise HTTPException(status_code=401, detail="Invalid API Key")

    if not file or not file.filename:
        raise HTTPException(status_code=400, detail="No file uploaded")

    # Build a safe temp filename
    safe_filename = file.filename.replace("/", "").replace("\\", "")
    temp_image_path = f"temp_{safe_filename}"

    try:
        # 2) Save upload to disk
        with open(temp_image_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        logger.info("Saved upload to %s", temp_image_path)

        # 3) Run detection
        results = model(temp_image_path)  # returns Results object
        logger.info("YOLO returned %d result(s)", len(results))

        # 4) Extract detected classes
        detected = []
        for r in results:
            # each r.boxes contains Box objects; convert to names if boxes exist
            for box in getattr(r, "boxes", []):
                # box.cls may be a tensor/float; int() ensures index
                try:
                    cls_idx = int(box.cls)
                    cls_name = model.names.get(cls_idx, str(cls_idx))
                except Exception:
                    cls_name = str(box.cls)
                detected.append(cls_name)

        # normalize names to lowercase for checking
        detected_lower = [d.lower() for d in detected]
        logger.info("Detected classes: %s", detected)

        # 5) PPE logic (adjust class names if your model uses different labels)
        person = any("person" in d for d in detected_lower) or any("people" in d for d in detected_lower)
        helmet = any("helmet" in d for d in detected_lower)
        vest = any("vest" in d or "safety vest" in d for d in detected_lower)
        without = any("without" in d for d in detected_lower)  # probably not used by model

        response = {
            "Person": "✅" if person else "❌",
            "Helmet": "✅" if helmet else "❌",
            "Safety Vest": "✅" if vest else "❌",
            "Without PPE": "⚠️" if without else "✅ Safe",
            "Detected Classes": detected,
        }

        # 6) Create annotated image file (if model produced an image)
        annotated_path = f"annotated_{safe_filename}"
        try:
            # results[0].plot() returns an ndarray image (if using ultralytics v8)
            if len(results) > 0:
                arr = results[0].plot()  # numpy array in BGR or RGB depending on version
                # Convert to PIL image and save as PNG (ensure dtype is uint8)
                im = Image.fromarray(arr)
                im.save(annotated_path)
                logger.info("Saved annotated image to %s", annotated_path)
        except Exception as e:
            logger.warning("Failed to save annotated image: %s", e)

        return JSONResponse(content=response)

    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Error processing upload: %s", exc)
        raise HTTPException(status_code=500, detail="Internal server error")
    finally:
        # 7) Cleanup temporary file
        try:
            if os.path.exists(temp_image_path):
                os.remove(temp_image_path)
                logger.info("Removed temp file %s", temp_image_path)
        except Exception as e:
            logger.warning("Failed to remove temp file: %s", e)