from ultralytics import YOLO

# Load the YOLOv8 model
model = YOLO("yolov8n.pt")  # YOLOv8n is a small, fast model

def detect_objects(image_path):
    """
    Runs YOLOv8 detection on the given image file path.
    Returns detection results.
    """
    results = model.predict(image_path)
    return results
