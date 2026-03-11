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
    allowed_extensions = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

    if not filename.lower().endswith(allowed_extensions):
        return templates.TemplateResponse(
            "index.html",
            {
                "request": request,
                "error": "Only image uploads are supported in deployment.",
            },
            status_code=400,
        )

    with open(upload_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    img = cv2.imread(upload_path)
    if img is not None:
        h, w = img.shape[:2]
        if h > 1280 or w > 1280:
            scale = 1280 / max(h, w)
            new_h, new_w = int(h * scale), int(w * scale)
            img = cv2.resize(img, (new_w, new_h))
            cv2.imwrite(upload_path, img)

    results = model.predict(
        source=upload_path,
        imgsz=640,
        conf=0.25,
        save=False,
    )

    output_file = os.path.basename(upload_path)
    dest_path = os.path.join(RESULT_DIR, output_file)
    annotated_image = results[0].plot()
    cv2.imwrite(dest_path, annotated_image)
    result_url = f"/static/results/{output_file}"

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
