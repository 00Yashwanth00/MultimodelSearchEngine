from fastapi import FastAPI, UploadFile, File
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import os
from fastapi.middleware.cors import CORSMiddleware


from api.services.search_service import text_search, image_search, hybrid_search

# ----------------------------
# CONFIG
# ----------------------------
IMAGE_DIR = "data/raw/Images"   # make sure this path is correct

app = FastAPI(title="Multimodal Search Engine 🚀")

# ----------------------------
# CORS CONFIG
# ----------------------------
origins = [
    "http://localhost:3000",  # React frontend
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,       # or ["*"] for all (dev only)
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ----------------------------
# STATIC FILE SERVING
# ----------------------------
# This exposes images at: http://127.0.0.1:8000/images/<filename>
app.mount(
    "/images",
    StaticFiles(directory=IMAGE_DIR),
    name="images"
)


# ----------------------------
# REQUEST MODEL
# ----------------------------
class TextQuery(BaseModel):
    query: str
    top_k: int = 5


# ----------------------------
# ROUTES
# ----------------------------
@app.post("/search/text")
def search_text(data: TextQuery):
    results = text_search(data.query, data.top_k)
    return {"results": results}


@app.post("/search/hybrid")
def search_hybrid_api(data: TextQuery):
    results = hybrid_search(data.query, data.top_k)
    return {"results": results}


@app.post("/search/image")
def search_image(file: UploadFile = File(...)):
    results = image_search(file.file)
    return {"results": results}


@app.get("/")
def root():
    return {"message": "Multimodal Search Engine API is running 🚀"}