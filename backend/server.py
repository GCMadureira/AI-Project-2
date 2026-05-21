from fastapi import FastAPI
from pydantic import BaseModel

from backend.models import analyse
from fastapi.middleware.cors import CORSMiddleware

class Query(BaseModel):
    ingredientList: list
    algoritmo: str

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

MAPPING = {"alface": 0, "tomate": 1, "queijo": 2, "fiambre": 3, "bacon": 4, "cebola": 5, "pickles": 6, "ketchup": 7, "mustard": 8}


@app.post("/query")
async def root(query: Query):
    algorithm = query.algoritmo
    ingredients = query.ingredientList

    ingredientCount = len(MAPPING)
    parameterValues = [0 for i in range(ingredientCount)]
    for ingredient in ingredients:
        if ingredient[0] in MAPPING:
            parameterValues[MAPPING[ingredient[0]]] = ingredient[1]

    predictedValue = analyse(algorithm, parameterValues)
    
    return {"predictedValue": predictedValue}
