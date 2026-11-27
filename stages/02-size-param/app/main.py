import lorem
from fastapi import FastAPI, HTTPException

MODEL_VERSION = "v2.0"

app = FastAPI(title="Inference API", version=MODEL_VERSION)

@app.get("/health")
def health() -> dict:
    return {"status": "ok"}

@app.get("/infer")
def infer(size: str = "sentence") -> dict:
    if size == "sentence":
        result = lorem.sentence()
    elif size == "paragraph":
        result = lorem.paragraph()
    elif size == "text":
        result = lorem.text()
    else:
        raise HTTPException(
            status_code=400,
            detail="Invalid size. Use 'sentence', 'paragraph', or 'text'."
        )
    return {
        "model_version": MODEL_VERSION,
        "result": result,
    }