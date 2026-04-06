from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import httpx, base64, os
from dotenv import load_dotenv

load_dotenv()

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["POST"],
    allow_headers=["*"],
)

PLANTID_API_KEY = os.getenv("PLANTID_API_KEY")
MODEL_VERSION = os.getenv("AI_MODEL_VERSION", "plant.id-v3")

@app.post("/detect")
async def detect(file: UploadFile = File(...)):
    image_data = await file.read()
    b64 = base64.b64encode(image_data).decode("utf-8")

    payload = {
        "images": [b64],
        "classification_level": "species",
        "similar_images": True,
    }

    async with httpx.AsyncClient() as client:
        response = await client.post(
            "https://plant.id/api/v3/identification",
            headers={"Api-Key": PLANTID_API_KEY, "Content-Type": "application/json"},
            json=payload,
            timeout=30,
        )

    if response.status_code != 201:
        raise HTTPException(status_code=502, detail="Plant.id API error")

    result = response.json()
    suggestions = result["result"]["classification"]["suggestions"]

    return {
        "model_version": MODEL_VERSION,
        "detections": [
            {
                "plant": s["name"],
                "probability": round(s["probability"] * 100, 2),
                "similar_images": s.get("similar_images", []),
            }
            for s in suggestions[:5]
        ]
    }

@app.get("/health")
def health():
    return {"status": "ok", "model_version": MODEL_VERSION}