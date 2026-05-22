from fastapi import FastAPI
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
from backend.models import analyse, test

import random
import base64
import os

class Query(BaseModel):
    ingredientList: list
    algoritmo: str

class Test(BaseModel):
    algoritmo: str
    testSize: float | None = None
    seed: int | None = None


app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

MAPPING = {"alface": 0, "tomate": 1, "queijo": 2, "fiambre": 3, "bacon": 4, "cebola": 5, "pickles": 6, "ketchup": 7, "mustard": 8}


@app.post("/query")
async def analyseQuery(query: Query):
    algorithm = query.algoritmo
    ingredients = query.ingredientList

    ingredientCount = len(MAPPING)
    parameterValues = [0 for i in range(ingredientCount)]
    for ingredient in ingredients:
        if ingredient[0] in MAPPING:
            parameterValues[MAPPING[ingredient[0]]] = ingredient[1]

    predictedValue = analyse(algorithm, parameterValues)
    
    diretorio = os.path.dirname(os.path.abspath(__file__))
    dir_os = os.path.join(diretorio,"output","result.png")

    with open(dir_os, "rb") as ficheiro:
        grafico = base64.b64encode(ficheiro.read()).decode('utf-8')

    return {
            "predictedValue": predictedValue,
            "grafico": grafico
            }

@app.post("/test")
async def testModel(testParameters: Test):
    algorithm = testParameters.algoritmo
    testSize = testParameters.testSize if testParameters.testSize is not None else 0.3
    seed = testParameters.seed if testParameters.seed is not None else random.randrange(4294967295)

    result = test(algorithm, testSize, seed)

    diretorio = os.path.dirname(os.path.abspath(__file__))
    dir_os = os.path.join(diretorio,"output","result.png")

    with open(dir_os, "rb") as ficheiro:
        grafico = base64.b64encode(ficheiro.read()).decode('utf-8')
    
    return {"meanError": result[0], "meanSquaredError": result[1], "medianError": result[2], "rSquared": result[3], "seed": result[4], "grafico": grafico}
