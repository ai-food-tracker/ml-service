from fastapi import FastAPI

app = FastAPI()

@app.get("/health")
def health():
    return {"status": "OK"}

@app.post("/predict")
def predict():
    # placeholder — real model comes later
    return {"food": "pizza", "confidence": 0.92}
