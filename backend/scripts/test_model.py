import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_squared_error, mean_absolute_error,  median_absolute_error, r2_score

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.ensemble import GradientBoostingRegressor

from sklearn.inspection import PartialDependenceDisplay

from sklearn.neighbors import KNeighborsRegressor, NearestNeighbors

import sys
import os
import numpy as np
import random

import matplotlib.pyplot as plt

from sklearn.tree import export_graphviz
import graphviz

DATASET_PATH = os.path.dirname(__file__) + "/../../datasets/dados.csv" # the name of the dataset to use
TARGET_COLUMN = "dinheiro_rendido"                                  # name of the column to predict
INCLUDED_COLUMNS = []                                               # names of the columns included in the training, empty to include everything
EXCLUDED_COLUMNS = []                                               # names of the columns excluded in the training, empty to exclude nothing
ALGORITHM = "knn"                                                   # choose and algorithm (for now from these ones): "linear", "forest", "gradient", "knn"
TEST_SIZE = 0.30                                                    # fraction of the entries to be used as a test dataset
SPLIT_SEED = 42                                                     # fixed seed to always split the entries the same way
VISUALIZE = True                                                   # enables/disables visualization

# loads the dataset from a CSV and selects the features to use according to the script parameters, returns the list of the features, the values of the feature entries themselves, and the list of the values of the feature to predict
def load_data():
    # load the data
    loaded_data = pd.read_csv(DATASET_PATH)

    # select which features to use
    features = [col for col in loaded_data.columns if col != TARGET_COLUMN]
    
    if len(INCLUDED_COLUMNS) != 0:
        features = [feature for feature in features if feature in INCLUDED_COLUMNS]
    
    if len(EXCLUDED_COLUMNS) != 0:
        features = [feature for feature in features if feature not in EXCLUDED_COLUMNS]

    X = loaded_data[features]
    y = loaded_data[TARGET_COLUMN]

    return features, X, y

# parses the command line arguments, returns a list where each entry is an argument
def parseArgs():
    if len(sys.argv) < 2:
        raise Exception("Wrong usage, do: python train_model.py (test or probe <entry>)")
    
    res = [sys.argv[1]]

    if res[0] not in ["test", "probe"]:
        raise Exception("Wrong usage, do: python train_model.py (test or probe <entry>)")

    if res[0] == "probe":
        if len(sys.argv) < 3:
            raise Exception("Wrong usage, do: python train_model.py probe <entry>")
        
        entry = []
        for i in range(2, len(sys.argv)):
            entry.append(sys.argv[i])
        
        res.append(entry)
    
    return res

# returns an instance of the chosen algorithm
def getAlgorithm():
    if ALGORITHM == "linear":
        reg = LinearRegression()
    elif ALGORITHM == "forest":
        reg = RandomForestRegressor()
    elif ALGORITHM == "gradient":
        reg = GradientBoostingRegressor()
    elif ALGORITHM == "knn":
        reg = KNeighborsRegressor(n_neighbors=7, weights="distance")
    else:
        raise ValueError("Unknown algorithm.")
    
    return reg

# visualizes the decision process if possible, for some it displays a plot on a new window, for others is saves an image with the decision tree
def visualize(reg, X, X_train, y_train, x_query, y_true):
    if ALGORITHM == "linear":
        coef = pd.Series(reg.coef_.ravel(), index=X.columns)
        coef = coef.reindex(coef.abs().sort_values().index)

        fig, ax = plt.subplots()
        bars = ax.barh(coef.index, coef.values)

        ax.margins(x=0.2)   # increase or decrease as needed

        ax.set_xlabel("Coeficientes")
        ax.set_ylabel("Ingredientes")

        ax.bar_label(bars, fmt="%.3f", padding=3)
        plt.tight_layout()
        plt.show()
    elif ALGORITHM == "forest":
        # plot the first tree from the forest
        #tree = reg.estimators_[0]

        #dot = export_graphviz(
        #    tree,
        #    out_file=None,
        #    feature_names=X.columns,
        #    filled=True,
        #    rounded=True,
        #    special_characters=True
        #)
        #graphviz.Source(dot).render("tree", format="svg", cleanup=True) # save it on an svg

        # plot feature importances
        importances = reg.feature_importances_
        fig, ax = plt.subplots()
        bars = ax.barh(X.columns, importances)

        ax.margins(x=0.2)   # increase or decrease as needed

        ax.set_xlabel("Importância dos Atributos")
        ax.set_ylabel("Ingredientes")

        ax.bar_label(bars, fmt="%.3f", padding=3)
        plt.tight_layout()
        plt.show()
    elif ALGORITHM == "gradient":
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

        plt.show()
    elif ALGORITHM == "knn":
        k = reg.n_neighbors

        # function that creates a graph based on the row received, draws the neighbours and, if possible, the difference between predicted and real value (if this last one exists)
        def draw_explanation(ax, xq_one_row, yq_true, title):
            nn = NearestNeighbors(n_neighbors=k).fit(X_train)
            distances, indices = nn.kneighbors(xq_one_row)

            distances = distances[0] 
            indices = indices[0]

            y_train_arr = np.asarray(y_train)
            neighbor_y = y_train_arr[indices] 

            order = np.argsort(distances)
            distances = distances[order]
            neighbor_y = neighbor_y[order]

            yq_pred = float(reg.predict(xq_one_row)[0])

            labels = [f"{i+1}\nd={distances[i]:.3f}" for i in range(k)]

            ax.bar(labels, neighbor_y, alpha=0.85)
            ax.axhline(yq_pred, color="red", linewidth=2, label=f"Pred = {yq_pred:.2f}")

            # if we know the real value, draw it
            if yq_true is not None:
                yq_true = float(yq_true)
                ax.axhline(yq_true, color="black", linestyle="--", linewidth=2, label=f"Real = {yq_true:.2f}")
                ax.set_title(f"{title} | erro abs = {abs(yq_true - yq_pred):.2f}")
            else:
                ax.set_title(title)

            ax.set_xlabel("Vizinho (distância)")
            ax.set_ylabel("y do vizinho")
            ax.legend()

        # single entry mode, we do not have the real value (y_true)
        if y_true is None:
            fig, ax = plt.subplots(figsize=(12, 4))
            draw_explanation(ax, x_query, None, f"KNN: {k} vizinhos (probe)")
            plt.tight_layout()
            plt.show()

        # here we do have the reals values, so show the best and worst prediction along with the real values
        else:
            y_test_arr = np.asarray(y_true)

            y_pred_all = reg.predict(x_query)
            errors = np.abs(y_test_arr - y_pred_all)

            best_pos = int(np.argmin(errors))
            worst_pos = int(np.argmax(errors))

            x_best = x_query.iloc[[best_pos]]
            y_best = y_test_arr[best_pos]

            x_worst = x_query.iloc[[worst_pos]]
            y_worst = y_test_arr[worst_pos]

            fig, axes = plt.subplots(nrows=2, ncols=1, figsize=(12, 9))

            # draw both graps in the same image
            draw_explanation(axes[0], x_best, y_best, f"Melhor previsão (k={k})")
            draw_explanation(axes[1], x_worst, y_worst, f"Pior previsão (k={k})")

            plt.tight_layout()
            plt.show()

def main():
    args = parseArgs()
    mode = args[0]
    if mode == "probe":
        entry = args[1]

    features, X, y = load_data()

    # if target is categorical, encode it
    label_encoder = None
    if y.dtype == "object":
        label_encoder = LabelEncoder()
        y = label_encoder.fit_transform(y)
    
    # encode the categorical columns as well
    categorical_cols = X.select_dtypes(include=['object', 'string']).columns
    X = pd.get_dummies(X, columns=categorical_cols)

    # split data, for the probe mode just use everything for training
    if mode == "test":
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=TEST_SIZE, random_state=SPLIT_SEED)
    else:
        X_train = X
        y_train = y

    # select the algorithm
    reg = getAlgorithm()

    # train it
    reg.fit(X_train, y_train)

    if mode == "test":
        y_pred = reg.predict(X_test)

        # print regression metrics
        # MAE is the average of the absolute differences between the predicted values and the true values in the used units, the lower the better (for example MAE = 0.5 means that on average the predictions are 0.5 euros away from the truth)
        # MSE is the same as above but squares the differences, penalizes larger errors much more, its units are euros^2 (not sure how useful this one will be)
        # MAE is the average of the absolute differences between the predicted values and the true values in the used units, similar to the mean error but way less sensitive to outliers
        # R^2 is the coefficient of determination, the closer it is to 1 the more perfect the model predictions are, if 0 then the model is not better than always predicting the mean of the y values, if <0 then the model is worse than always predicting the mean (basically useless)
        print("Mean Absolute Error (closer to 0 is good):", mean_absolute_error(y_test, y_pred), "€")
        print("Mean Squared Error (closer to 0 is good):", mean_squared_error(y_test, y_pred), "€")
        print("Median Absolute Error (closer to 0 is good):", median_absolute_error(y_test, y_pred), "€")
        print("R^2 Score (closer to 1 is good):", r2_score(y_test, y_pred))

    elif mode == "probe":
        X_raw_columns = features

        # get the raw feature names from training (before encoding)
        if len(INCLUDED_COLUMNS) != 0:
            X_raw_columns = [feature for feature in X_raw_columns if feature in INCLUDED_COLUMNS]
        if len(EXCLUDED_COLUMNS) != 0:
            X_raw_columns = [feature for feature in X_raw_columns if feature not in EXCLUDED_COLUMNS]

        # check that probe entry matches original features
        if len(entry) != len(X_raw_columns):
            raise Exception(f"Probe entry length {len(entry)} doesn't match required raw features {len(X_raw_columns)}")
    
        # get the dataframe and convert every entry into the correct datatype
        probe_df = pd.DataFrame([entry], columns=X_raw_columns)
        for col in probe_df.columns:
            probe_df[col] = probe_df[col].astype(X[col].dtype)

        probe_encoded = pd.get_dummies(probe_df)
        probe_encoded = probe_encoded.reindex(columns=X.columns, fill_value=0)

        predicted_value = reg.predict(probe_encoded)[0]
        print("Predicted value for probe entry:", predicted_value, "€")

    # if possible, visualize the process of the decision
    if VISUALIZE:
        if mode == "test":
            visualize(reg, X, X_train, y_train, X_test, y_test)
        else:
            visualize(reg, X, X, y, probe_encoded, None)

if __name__ == '__main__':
    main()


