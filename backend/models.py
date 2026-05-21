import pandas as pd
from sklearn.preprocessing import LabelEncoder

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.ensemble import GradientBoostingRegressor

from sklearn.inspection import PartialDependenceDisplay

import os
import matplotlib.pyplot as plt
import cairosvg


DATASET_PATH = os.path.dirname(__file__) + "/../datasets/dados.csv" # the name of the dataset to use
TARGET_COLUMN = "dinheiro_rendido"                                  # name of the column to predict

ALGORITHM = "gradient"                                                   # choose and algorithm (for now from these ones): "linear", "forest", "gradient"
TEST_SIZE = 0.30                                                    # fraction of the entries to be used as a test dataset
SPLIT_SEED = 42                                                     # fixed seed to always split the entries the same way
VISUALIZE = True                                                   # enables/disables visualization

# loads the dataset from a CSV, returns the list of the features, the values of the feature entries themselves, and the list of the values of the feature to predict
def load_data():
    # load the data
    loaded_data = pd.read_csv(DATASET_PATH)

    features = [col for col in loaded_data.columns if col != TARGET_COLUMN]

    X = loaded_data[features]
    y = loaded_data[TARGET_COLUMN]

    return features, X, y

# returns an instance of the chosen algorithm
def getAlgorithm(algorithm):
    if algorithm == "linear":
        reg = LinearRegression()
    elif algorithm == "forest":
        reg = RandomForestRegressor()
    elif algorithm == "gradient":
        reg = GradientBoostingRegressor()
    else:
        raise ValueError("Unknown algorithm.")
    
    return reg

# visualizes the decision process by saving a plot image
def visualize(algorithm, reg, X):
    if algorithm == "linear":
        fig, ax = plt.subplots()
        bars = ax.barh(X.columns, reg.coef_.ravel())

        ax.margins(x=0.2)   # increase or decrease as needed

        ax.set_xlabel("Coeficientes")
        ax.set_ylabel("Ingredientes")

        ax.bar_label(bars, fmt="%.3f", padding=3)
        plt.tight_layout()

    elif algorithm == "forest":
        # plot feature importances
        importances = reg.feature_importances_
        fig, ax = plt.subplots()
        bars = ax.barh(X.columns, importances)

        ax.margins(x=0.2)   # increase or decrease as needed

        ax.set_xlabel("Importância dos Atributos")
        ax.set_ylabel("Ingredientes")

        ax.bar_label(bars, fmt="%.3f", padding=3)
        plt.tight_layout()

    elif algorithm == "gradient":
        # stop the stupid warning
        X = X.astype({col: float for col in X.select_dtypes(include="int").columns})

        fig, ax = plt.subplots(3, 3, figsize=(15, 9))
        PartialDependenceDisplay.from_estimator(reg, X, features=list(X.columns), ax=ax)

        axes = ax.ravel()

        # use the first axe as the "master"
        master = axes[0]
        for a in axes:
            if a is master:
                continue

            # remove any axis sharing that may exist
            try:
                a.sharey(master) # ensure it's in the shared group
                a._shared_axes["y"].remove(a) # remove from shared y group
            except Exception:
                pass

        # remove the repeated labels
        for a in axes:
            a.set_ylabel("")

        # adjust spacing for easier viewing
        fig.subplots_adjust(left=0.12, wspace=0.25, hspace=0.35)
        fig.text(0.05, 0.5, "Interferência Parcial no Lucro Médio", va="center", rotation="vertical", fontsize=14)

    plt.savefig("backend/output/result.svg")

def analyse(algorithm, parameterValues):
    features, X, y = load_data()

    # check that query matches original features
    if len(parameterValues) != len(features):
        raise Exception(f"Query length {len(parameterValues)} doesn't match required features {len(features)}")

    # if target is categorical, encode it
    label_encoder = None
    if y.dtype == "object":
        label_encoder = LabelEncoder()
        y = label_encoder.fit_transform(y)
    
    # encode the categorical columns as well
    categorical_cols = X.select_dtypes(include=['object', 'string']).columns
    X = pd.get_dummies(X, columns=categorical_cols)

    # select the algorithm
    reg = getAlgorithm(algorithm)

    # train it
    reg.fit(X, y)

    # get the dataframe and convert every entry into the correct datatype
    probe_df = pd.DataFrame([parameterValues], columns=features)
    for col in probe_df.columns:
        probe_df[col] = probe_df[col].astype(X[col].dtype)

    probe_encoded = pd.get_dummies(probe_df)
    probe_encoded = probe_encoded.reindex(columns=X.columns, fill_value=0)

    predicted_value = reg.predict(probe_encoded)[0]

    # save the visualization image for the frontend to display
    visualize(algorithm, reg, X)

    cairosvg.svg2png(url="backend/output/result.svg", write_to="backend/output/result.png")

    return predicted_value
