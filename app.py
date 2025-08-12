import os
import io
import time
import threading
import asyncio
from fastapi import FastAPI, Request, HTTPException, Form
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
from typing import Optional
from PIL import Image
import boto3
import torch
from diffusers import StableDiffusionPipeline, StableDiffusionImg2ImgPipeline
from starlette.middleware.sessions import SessionMiddleware

# --------- AWS S3 Setup ---------
AWS_S3_BUCKET = os.environ.get("AWS_S3_BUCKET", "your-bucket-name")
AWS_REGION = os.environ.get("AWS_REGION", "us-east-1")

try:
    s3_client = boto3.client("s3", region_name=AWS_REGION)
except Exception as e:
    print(f"Warning: Could not initialize S3 client: {e}")
    s3_client = None

# --------- App Setup ---------
app = FastAPI(title="AI Image Generator", description="Docker-based AI Image Generation with AWS S3 Storage")
app.add_middleware(SessionMiddleware, secret_key="super-secret-key-change-in-production")

# Create directories if they don't exist
os.makedirs("templates", exist_ok=True)
os.makedirs("static", exist_ok=True)
os.makedirs("generated_images", exist_ok=True)

templates = Jinja2Templates(directory="templates")
app.mount("/static", StaticFiles(directory="static"), name="static")
app.mount("/generated_images", StaticFiles(directory="generated_images"), name="generated_images")

# --------- Globals ---------
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

models = {
    "stable-diffusion-v1-5": "runwayml/stable-diffusion-v1-5",
    "stable-diffusion-v2-1": "stabilityai/stable-diffusion-2-1"
}
current_model_key = "stable-diffusion-v1-5"
current_pipe_txt2img = None
current_pipe_img2img = None
generation_thread = None
generation_stop_flag = False
generation_result = {"path": None, "time": None, "status": "idle"}

# --------- Utils ---------
def load_models(model_key):
    global current_pipe_txt2img, current_pipe_img2img
    repo = models[model_key]
    print(f"Loading model: {repo}")

    # Load text-to-image model
    current_pipe_txt2img = StableDiffusionPipeline.from_pretrained(
        repo,
        torch_dtype=torch.float16 if device == "cuda" else torch.float32,
    )
    current_pipe_txt2img.to(device)

    # Load image-to-image model
    current_pipe_img2img = StableDiffusionImg2ImgPipeline.from_pretrained(
        repo,
        torch_dtype=torch.float16 if device == "cuda" else torch.float32,
    )
    current_pipe_img2img.to(device)

    print(f"Model {repo} loaded successfully")

def upload_to_s3(file_path, s3_key):
    if s3_client and AWS_S3_BUCKET != "your-bucket-name":
        try:
            with open(file_path, "rb") as f:
                s3_client.upload_fileobj(f, AWS_S3_BUCKET, s3_key)
            return f"https://{AWS_S3_BUCKET}.s3.{AWS_REGION}.amazonaws.com/{s3_key}"
        except Exception as e:
            print(f"Error uploading to S3: {e}")
    return None

def generate_image_sync(prompt, steps=50, guidance=7.5, width=512, height=512, seed=None, fmt="png", mode="txt2img", input_image=None, strength=0.5):
    global generation_stop_flag
    generation_stop_flag = False

    generator = torch.manual_seed(seed) if seed else None

    if mode == "txt2img":
        image = current_pipe_txt2img(
            prompt,
            num_inference_steps=steps,
            guidance_scale=guidance,
            width=width,
            height=height,
            generator=generator
        ).images[0]
    else:  # img2img
        image = current_pipe_img2img(
            prompt,
            image=input_image,
            strength=strength,
            num_inference_steps=steps,
            guidance_scale=guidance,
            width=width,
            height=height,
            generator=generator
        ).images[0]

    if generation_stop_flag:
        raise Exception("Generation stopped")

    # Save with timestamp to avoid conflicts
    timestamp = int(time.time())
    filename = f"generated_image_{timestamp}.{fmt}"
    out_path = f"generated_images/{filename}"

    image.save(out_path, format=fmt.upper())
    return out_path

def generation_worker(prompt, steps, guidance, width, height, seed, fmt, mode="txt2img", input_image=None, strength=0.5):
    global generation_result
    try:
        generation_result["status"] = "generating"
        start = time.time()
        img_path = generate_image_sync(prompt, steps, guidance, width, height, seed, fmt, mode, input_image, strength)
        duration = round(time.time() - start, 2)
        generation_result["path"] = img_path
        generation_result["time"] = duration
        generation_result["status"] = "completed"
    except Exception as e:
        print(f"Generation error: {e}")
        generation_result["path"] = None
        generation_result["time"] = None
        generation_result["status"] = "failed"

# --------- API Models ---------
class GenRequest(BaseModel):
    prompt: str
    steps: int = 50
    guidance: float = 7.5
    width: int = 512
    height: int = 512
    seed: Optional[int] = None
    fmt: str = "png"
    mode: str = "txt2img"
    strength: float = 0.5

class ModelManagerRequest(BaseModel):
    action: str  # 'add' or 'remove' or 'switch'
    model_key: str
    repo_name: Optional[str] = None

# --------- Routes ---------
@app.on_event("startup")
async def startup_event():
    print("Starting AI Image Generator...")
    try:
        load_models(current_model_key)
    except Exception as e:
        print(f"Error loading models on startup: {e}")

@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    is_admin = request.session.get("admin", False)
    return templates.TemplateResponse(
        "index.html",
        {
            "request": request,
            "models": models,
            "current_model": current_model_key,
            "is_admin": is_admin,
        }
    )

@app.post("/generate")
async def generate(data: GenRequest):
    global generation_thread, generation_result, current_pipe_txt2img, current_pipe_img2img

    if current_pipe_txt2img is None:
        return JSONResponse({"error": "Models not loaded yet"}, status_code=500)

    if generation_result.get("status") == "generating":
        return JSONResponse({"error": "Generation already in progress"}, status_code=400)

    generation_result = {"path": None, "time": None, "status": "idle"}
    generation_thread = threading.Thread(
        target=generation_worker,
        args=(data.prompt, data.steps, data.guidance, data.width, data.height, data.seed, data.fmt, data.mode, None, data.strength)
    )
    generation_thread.start()
    generation_thread.join()

    if not generation_result.get("path"):
        return JSONResponse({"error": "Generation failed or was stopped"}, status_code=400)

    # Upload to S3 if configured
    s3_url = None
    if s3_client:
        s3_key = os.path.basename(generation_result["path"])
        s3_url = upload_to_s3(generation_result["path"], s3_key)

    return {
        "image_url": f"/{generation_result['path']}",
        "generation_time": generation_result["time"],
        "s3_url": s3_url,
        "status": generation_result["status"]
    }

@app.get("/status")
async def get_status():
    return {
        "status": generation_result.get("status", "idle"),
        "current_model": current_model_key,
        "device": device,
        "available_models": list(models.keys())
    }

@app.post("/stop")
async def stop_generation():
    global generation_stop_flag
    generation_stop_flag = True
    generation_result["status"] = "stopped"
    return {"status": "stopped"}

@app.post("/reset")
async def reset_generation():
    global generation_result
    generation_result = {"path": None, "time": None, "status": "idle"}
    return {"status": "reset"}

@app.post("/admin/login")
async def admin_login(request: Request, username: str = Form(...), password: str = Form(...)):
    # Change these credentials for production!
    if username == "admin" and password == "adminpassword":
        request.session["admin"] = True
        return RedirectResponse("/", status_code=302)
    raise HTTPException(status_code=401, detail="Unauthorized")

@app.post("/admin/logout")
async def admin_logout(request: Request):
    request.session.clear()
    return RedirectResponse("/", status_code=302)

@app.post("/admin/model")
async def manage_model(request: Request, data: ModelManagerRequest):
    if not request.session.get("admin"):
        raise HTTPException(status_code=403, detail="Forbidden - Admin access required")

    global models, current_pipe_txt2img, current_pipe_img2img, current_model_key

    if data.action == "add" and data.repo_name:
        models[data.model_key] = data.repo_name
        return {"status": "success", "message": f"Added model {data.model_key}", "models": models, "current_model": current_model_key}

    elif data.action == "remove" and data.model_key in models:
        if len(models) <= 1:
            raise HTTPException(status_code=400, detail="Cannot remove the last model")
        del models[data.model_key]
        if current_model_key == data.model_key:
            current_model_key = next(iter(models))
            load_models(current_model_key)
        return {"status": "success", "message": f"Removed model {data.model_key}", "models": models, "current_model": current_model_key}

    elif data.action == "switch" and data.model_key in models:
        if current_model_key != data.model_key:
            current_model_key = data.model_key
            load_models(current_model_key)
        return {"status": "success", "message": f"Switched to model {data.model_key}", "models": models, "current_model": current_model_key}

    else:
        raise HTTPException(status_code=400, detail="Invalid request parameters")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
