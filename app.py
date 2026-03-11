from fastapi import FastAPI, UploadFile, File, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from ultralytics import YOLO
import shutil
import os
import uuid
import cv2

app = FastAPI()

model = YOLO("model/best.pt")

UPLOAD_DIR = "static/uploads"
RESULT_DIR = "static/results"

os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)

app.mount("/static", StaticFiles(directory="static"), name="static")

templates = Jinja2Templates(directory="templates")


@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


@app.post("/detect")
async def detect(request: Request, file: UploadFile = File(...)):

    filename = str(uuid.uuid4()) + "_" + file.filename
    upload_path = os.path.join(UPLOAD_DIR, filename)

    with open(upload_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    # Check if it's a video
    is_video = filename.lower().endswith(('.mp4', '.avi', '.mov', '.mkv', '.flv', '.wmv'))

    if not is_video:
        # Handle image files
        img = cv2.imread(upload_path)
        if img is not None:
            h, w = img.shape[:2]
            if h > 1280 or w > 1280:
                # Resize to max 1280px on longest side
                scale = 1280 / max(h, w)
                new_h, new_w = int(h * scale), int(w * scale)
                img = cv2.resize(img, (new_w, new_h))
                cv2.imwrite(upload_path, img)

        results = model.predict(
            source=upload_path,
            save=True,
            conf=0.25,
            imgsz=640,
            exist_ok=True
        )

        # Get the output image from YOLO results
        output_file = os.path.basename(results[0].path)
        source_path = os.path.join(results[0].save_dir, output_file)
        
        # Copy to static/results directory
        dest_path = os.path.join(RESULT_DIR, output_file)
        if os.path.exists(source_path):
            shutil.copy(source_path, dest_path)
        
        result_url = f"/static/results/{output_file}"

    else:
        # Handle video files with frame-by-frame processing
        output_filename = os.path.splitext(filename)[0] + "_detected.mp4"
        output_path = os.path.join(RESULT_DIR, output_filename)
        
        # Open video
        cap = cv2.VideoCapture(upload_path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        # Resize if too large
        if height > 1280 or width > 1280:
            scale = 1280 / max(height, width)
            width = int(width * scale)
            height = int(height * scale)
        
        # Initialize video writer
        fourcc = cv2.VideoWriter_fourcc(*'avc1')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        frame_count = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Resize frame if needed
            if frame.shape[0] > 1280 or frame.shape[1] > 1280:
                scale = 1280 / max(frame.shape[0], frame.shape[1])
                new_h, new_w = int(frame.shape[0] * scale), int(frame.shape[1] * scale)
                frame = cv2.resize(frame, (new_w, new_h))
            
            # Run detection on frame
            results = model.predict(frame, conf=0.25, imgsz=640, verbose=False)
            
            # Plot results on frame
            annotated_frame = results[0].plot()
            
            # Resize back to output size if needed
            if annotated_frame.shape[0] != height or annotated_frame.shape[1] != width:
                annotated_frame = cv2.resize(annotated_frame, (width, height))
            
            # Write frame
            out.write(annotated_frame)
            frame_count += 1
            
            # Limit processing to first 300 frames to save time
            if frame_count >= 300:
                break
        
        cap.release()
        out.release()
        
        result_url = f"/static/results/{output_filename}"

    return templates.TemplateResponse(
        "index.html",
        {
            "request": request,
            "result": result_url
        }
    )

import os
import uvicorn

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 10000))
    uvicorn.run("app:app", host="0.0.0.0", port=port)