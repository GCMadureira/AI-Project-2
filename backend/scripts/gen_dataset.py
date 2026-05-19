import numpy as np
import pandas as pd

import os

def gerar_dataset_hamburguers(n_amostras=1000, qtd_max=10):
    ingredientes = ['alface', 'tomate', 'queijo', 'fiambre', 'bacon', 'cebola', 'pickles', 'ketchup', 'mostarda']

    counts = np.arange(qtd_max + 1)
    qtd_pesos = 0.65 ** counts
    probs = qtd_pesos / qtd_pesos.sum()

    data = np.random.choice(counts, size=(n_amostras, len(ingredientes)), p=probs)
    df = pd.DataFrame(data, columns=ingredientes)

    pesos = {
        'alface': 0.5,
        'tomate': 0.5,
        'queijo': 2.0,  
        'fiambre': 1.2,
        'bacon': 2.5,
        'cebola': 0.3,
        'pickles': -1.5,
        'ketchup': 0.2,
        'mostarda': 0.4
    }

    lucro = sum(df[ing] * pesos[ing] for ing in ingredientes)
    ruido = np.random.normal(-2, 2, n_amostras)
    
    df['dinheiro_rendido'] = 5.0 + lucro + ruido
    df['dinheiro_rendido'] = df['dinheiro_rendido']
    
    return df

df_hamburguers = gerar_dataset_hamburguers(500, 7)

print(df_hamburguers.head())
print("\nCorrelação com o Dinheiro:")
print(df_hamburguers.corr()['dinheiro_rendido'].sort_values(ascending=False))
df_hamburguers.to_csv(os.path.dirname(__file__) + "/../../datasets/dados.csv", index=False)
