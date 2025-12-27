from fastapi import FastAPI, UploadFile, File, HTTPException
import shutil
import os
import uuid
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles


from src.core.pipeline import DeepFakePipeline

app = FastAPI(title="DeepFake Detection API", version="1.0")

pipeline = DeepFakePipeline(device="cpu")

UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

app.mount("/ui", StaticFiles(directory="src/ui"), name="ui")

@app.get("/", response_class=HTMLResponse)
def home():
    with open("src/ui/index.html", "r") as f:
        return f.read()
    


    
@app.post("/analyze")
async def analyze(file: UploadFile):
    path = save_temp(file)

    if file.filename.lower().endswith((".jpg", ".png", ".jpeg")):
        return pipeline.run_on_image(path)
    else:
        return pipeline.run_on_video(path)
    
@app.post("/analyze/image")
async def analyze_image(file: UploadFile = File(...)):
    path = f"tmp_{file.filename}"
    with open(path, "wb") as f:
        f.write(await file.read())

    result = pipeline.run_on_image(path)
    os.remove(path)
    return result



@app.post("/analyze/video")
async def analyze_video(file: UploadFile = File(...)):
    if not file.filename.endswith((".mp4", ".mov", ".avi")):
        raise HTTPException(status_code=400, detail="Unsupported video format")

    uid = str(uuid.uuid4())
    video_path = os.path.join(UPLOAD_DIR, f"{uid}_{file.filename}")

    with open(video_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    try:
        result = pipeline.run_on_video(video_path)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        os.remove(video_path)

    return result
