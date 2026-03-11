# Retail Snack Detector

FastAPI web app for detecting retail snack products in uploaded images and videos using a trained YOLO model.

## Features

- Upload an image or video from the browser
- Run YOLO-based retail snack detection
- Preview annotated image or processed video in the same page
- Limits large media dimensions to reduce processing cost

## Project Structure

```text
retail-snack-detector/
├── app.py
├── model/
│   └── best.pt
├── static/
│   ├── results/
│   └── uploads/
├── templates/
│   └── index.html
└── requirements.txt
```

## Requirements

- Python 3.10+
- `pip`

## Installation

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

If `torch` installation from `requirements.txt` fails on your machine, install PyTorch separately from the official CPU wheel index and then rerun the remaining dependencies.

## Run Locally

```bash
python app.py
```

The app starts on `http://127.0.0.1:10000` by default. You can override the port with the `PORT` environment variable.

## Usage

1. Open the app in your browser.
2. Upload an image or video file.
3. Wait for inference to finish.
4. View the annotated result on the page.

## Notes

- Video processing is limited to the first 300 frames.
- Uploaded files and generated results are runtime artifacts and should not be committed.
- The model file is stored at `model/best.pt`.
