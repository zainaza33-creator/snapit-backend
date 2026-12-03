import torch
import numpy as np
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from sam2.sam2_image_predictor import SAM2ImagePredictor
from sam2.build_sam import build_sam2
from PIL import Image
import io
import json

app = FastAPI()

# Allow your future frontend to talk to this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], # We will restrict this later
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load the model explicitly on the CPU
checkpoint = "./checkpoints/sam2.1_hiera_small.pt"
model_cfg = "configs/sam2.1/sam2.1_hiera_s.yaml"

# THE FIX IS HERE: Adding device="cpu" prevents the CUDA/NVIDIA error
sam_model = build_sam2(model_cfg, checkpoint, device="cpu")
predictor = SAM2ImagePredictor(sam_model)

@app.get("/")
def read_root():
    return {"status": "Snapit API is running!"}

@app.post("/segment")
async def segment(image: UploadFile = File(...), points: str = Form(...)):
    # points comes in as a JSON string like "[[x1, y1]]"
    img_bytes = await image.read()
    img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    img_array = np.array(img)
    
    predictor.set_image(img_array)
    
    # Parse the points from the frontend
    coords = json.loads(points)
    input_points = np.array(coords)
    input_labels = np.array([1] * len(coords)) # 1 means foreground (the thing we clicked)
    
    masks, scores, _ = predictor.predict(
        point_coords=input_points,
        point_labels=input_labels,
        multimask_output=False
    )
    
    # Return the mask as a list of 0s and 1s, and the confidence score
    mask = masks[0].astype(np.uint8)
    return {"mask": mask.tolist(), "score": float(scores[0])}

# 👇 THIS MUST BE AT THE VERY BOTTOM, WITH NO INDENTATION 👇
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)