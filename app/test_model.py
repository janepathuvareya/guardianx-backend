from model import detect_objects

# Path to your image
image_path = r"C:\Users\co_be\OneDrive\Desktop\guardianx-backend\app\cat.jpeg"

# Run YOLOv8 detection
results = detect_objects(image_path)

# Annotate and save the image directly using YOLOv8's built-in save
results[0].plot()  # this adds boxes to the image

# Save annotated image
output_path = r"C:\Users\co_be\OneDrive\Desktop\guardianx-backend\app\image_detected.jpeg"
results[0].save(output_path)  # saves annotated image

print(f"Detection complete! Saved annotated image as {output_path}")
