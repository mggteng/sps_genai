from typing import Union
from fastapi import FastAPI, File, HTTPException, Query, Response, UploadFile
from pydantic import BaseModel
from app.bigram_model import BigramModel
from app.embedding_model import EmbeddingModel
from app.classifier import CIFAR10Classifier, WEIGHTS_PATH
from app.digit_generator import DigitGenerator, WEIGHTS_PATH as GAN_WEIGHTS_PATH
from app.diffusion_generator import DiffusionGenerator, WEIGHTS_PATH as DIFFUSION_WEIGHTS_PATH
from app.ebm_generator import EBMGenerator, WEIGHTS_PATH as EBM_WEIGHTS_PATH

app = FastAPI()

# Sample corpus for the bigram model
corpus = [
    "The Count of Monte Cristo is a novel written by Alexandre Dumas. \
It tells the story of Edmond Dantès, who is falsely imprisoned and later seeks revenge.",
    "this is another example sentence",
    "we are generating text based on bigram probabilities",
    "bigram models are simple but effective"
]

bigram_model = BigramModel(corpus)

# Word embedding model (spaCy en_core_web_lg) from Module 2 Practical 3
embedding_model = EmbeddingModel()

# CIFAR-10 image classifier (Assignment 2): the CNN64 model from helper_lib,
# trained by train_cifar10_cnn64.py. Loaded only if the trained weights exist.
classifier = CIFAR10Classifier() if WEIGHTS_PATH.exists() else None

# MNIST digit GAN (Assignment 3): the MNIST_GAN model from helper_lib, trained by
# train_mnist_gan.py. Loaded only if the trained weights exist.
digit_generator = DigitGenerator() if GAN_WEIGHTS_PATH.exists() else None

# CIFAR-10 diffusion model (Assignment 4): the CIFAR10_Diffusion model from helper_lib,
# trained by train_cifar10_diffusion.py. Loaded only if the trained weights exist.
diffusion_generator = DiffusionGenerator() if DIFFUSION_WEIGHTS_PATH.exists() else None

# CIFAR-10 energy-based model (Assignment 4): the EBM model from helper_lib,
# trained by train_cifar10_ebm.py. Loaded only if the trained weights exist.
ebm_generator = EBMGenerator() if EBM_WEIGHTS_PATH.exists() else None

class TextGenerationRequest(BaseModel):
    start_word: str
    length: int

class EmbeddingRequest(BaseModel):
    word: str

class SimilarityRequest(BaseModel):
    word1: str
    word2: str

@app.get("/")
def read_root():
    return {"Hello": "World"}

@app.post("/generate")
def generate_text(request: TextGenerationRequest):
    generated_text = bigram_model.generate_text(request.start_word, request.length)
    return {"generated_text": generated_text}

@app.post("/embedding")
def get_embedding(request: EmbeddingRequest):
    embedding = embedding_model.calculate_embedding(request.word)
    return {"word": request.word, "embedding": embedding.tolist()}

@app.post("/similarity")
def get_similarity(request: SimilarityRequest):
    similarity = embedding_model.calculate_similarity(request.word1, request.word2)
    return {"word1": request.word1, "word2": request.word2, "similarity": float(similarity)}

@app.post("/classify")
async def classify_image(file: UploadFile = File(...)):
    """Classify an uploaded image into one of the 10 CIFAR-10 classes."""
    if classifier is None:
        raise HTTPException(
            status_code=503,
            detail="Classifier weights not found. Run train_cifar10_cnn64.py first.",
        )
    image_bytes = await file.read()
    try:
        result = classifier.predict(image_bytes)
    except Exception:
        raise HTTPException(status_code=400, detail="Could not read the uploaded file as an image.")
    return {"filename": file.filename, **result}

@app.get("/generate_digits", response_class=Response,
         responses={200: {"content": {"image/png": {}}}})
def generate_digits(
    num_images: int = Query(16, ge=1, le=64, description="How many digits to generate (1-64)"),
    seed: Union[int, None] = Query(None, description="Optional random seed, for repeatable output"),
):
    """Generate new hand-written digits with the MNIST GAN and return them as a PNG grid."""
    if digit_generator is None:
        raise HTTPException(
            status_code=503,
            detail="GAN weights not found. Run train_mnist_gan.py first.",
        )
    png_bytes = digit_generator.generate(num_images=num_images, seed=seed)
    return Response(content=png_bytes, media_type="image/png")

@app.get("/generate_diffusion", response_class=Response,
         responses={200: {"content": {"image/png": {}}}})
def generate_diffusion(
    num_images: int = Query(16, ge=1, le=64, description="How many images to generate (1-64)"),
    diffusion_steps: int = Query(50, ge=1, le=500, description="Reverse diffusion steps (more: slower but cleaner)"),
    seed: Union[int, None] = Query(None, description="Optional random seed, for repeatable output"),
):
    """Generate new CIFAR-10-style images with the diffusion model and return them as a PNG grid."""
    if diffusion_generator is None:
        raise HTTPException(
            status_code=503,
            detail="Diffusion weights not found. Run train_cifar10_diffusion.py first.",
        )
    png_bytes = diffusion_generator.generate(num_images=num_images, diffusion_steps=diffusion_steps, seed=seed)
    return Response(content=png_bytes, media_type="image/png")

@app.get("/generate_ebm", response_class=Response,
         responses={200: {"content": {"image/png": {}}}})
def generate_ebm(
    num_images: int = Query(16, ge=1, le=64, description="How many images to generate (1-64)"),
    steps: int = Query(1000, ge=1, le=3000, description="Langevin dynamics steps (more: slower but lower energy)"),
    seed: Union[int, None] = Query(None, description="Optional random seed, for repeatable output"),
):
    """Generate new CIFAR-10-style images with the energy-based model (Langevin dynamics) and return a PNG grid."""
    if ebm_generator is None:
        raise HTTPException(
            status_code=503,
            detail="EBM weights not found. Run train_cifar10_ebm.py first.",
        )
    png_bytes = ebm_generator.generate(num_images=num_images, steps=steps, seed=seed)
    return Response(content=png_bytes, media_type="image/png")
