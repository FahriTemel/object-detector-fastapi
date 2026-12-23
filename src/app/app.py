from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.responses import RedirectResponse

from src.pred.image_classifier import torch_run_classifier

app = FastAPI(title="Image Classifier API")


@app.get("/", include_in_schema=False)
def read_main():
    return RedirectResponse("/docs")


@app.post("/predict")
def predict(file: UploadFile):
    prediction = torch_run_classifier(file.file)
    if prediction is None:
        raise HTTPException(status_code=400, detail="Dosya bir görüntü olarak açılamadı")

    return {"predicted_label": prediction[0], "probability": prediction[1]}
