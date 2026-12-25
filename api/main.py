from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.service import load_bundle, predict

app = FastAPI(title="Used-Car Price API (Pakistan, 2021 prices)")


class Car(BaseModel):
    make: str = Field(examples=["Toyota"])
    model: str = Field(examples=["Corolla"])
    version: str = Field(examples=["GLi 1.3 VVTi"])
    make_year: int = Field(ge=1980, le=2021)
    cc: int = Field(ge=500, le=7000)
    mileage: int = Field(ge=0, le=1_000_000)
    assembly: Literal["Local", "Imported"]
    transmission: Literal["Manual", "Automatic"]
    registered_city: str


@app.get("/health")
def health():
    return {"status": "ok", "model": load_bundle()["metadata"]["model_name"]}


@app.post("/predict")
def estimate(car: Car):
    try:
        return predict(car.model_dump())
    except ValueError as err:
        raise HTTPException(422, str(err)) from err
