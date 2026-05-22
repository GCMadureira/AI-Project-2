from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_squared_error, mean_absolute_error,  median_absolute_error, r2_score

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.neighbors import KNeighborsRegressor, NearestNeighbors

from sklearn.inspection import PartialDependenceDisplay

import os
import random
import matplotlib.pyplot as plt
import cairosvg
import pandas as pd
import numpy as np


DATASET_PATH = os.path.dirname(__file__) + "/../datasets/dados.csv" 
TARGET_COLUMN = "dinheiro_rendido"                                  

def load_data():
    """Loads the data from the CSV specified in DATASET_PATH.

    Returns
    ----------
    features: the feature names that will be used as training parameters
    X: a list of lists with each element being an entry in the CSV
    y: the list of values for the target column parameter
    """

    loaded_data = pd.read_csv(DATASET_PATH)

    features = [col for col in loaded_data.columns if col != TARGET_COLUMN]

    X = loaded_data[features]
    y = loaded_data[TARGET_COLUMN]

    return features, X, y

# returns an instance of the chosen algorithm
def getAlgorithm(algorithm):
    """Creates the algorithm instance based on the provided argument.

    Returns
    ----------
    reg: the created algorithm instance
    """

    if algorithm == "linear":
        reg = LinearRegression()
    elif algorithm == "forest":
        reg = RandomForestRegressor()
    elif algorithm == "gradient":
        reg = GradientBoostingRegressor()
    elif algorithm == "knn":
        reg = KNeighborsRegressor(n_neighbors=7, weights="distance") # 7 neighbours gave the best result
    else:
        raise ValueError("Unknown algorithm.")
    
    return reg

# visualizes the decision process by saving a plot image
def visualize(algorithm, reg, X, X_train, y_train, X_test, y_test=None):
    """Saves the visualization of the algorithm's decision process in a result.svg file. The saved details are different for each algorithm.

    Parameters
    ----------
    algorithm: the name of the used algorithm
    reg: the algorithm instance
    X: a list of lists with each element being an entry in the used dataset
    X_train: a subset from the argument above, used for training the model
    y_train: the list with the result parameter values corresponding to the entries in X_train
    X_test: the entries used to test the model, should be contained in X_train
    y_test: optional argument, is the list with the real result parameter values corresponding to X_test, might be unknown
    """
    if algorithm == "linear":
        coef = pd.Series(reg.coef_.ravel(), index=X.columns)
        coef = coef.reindex(coef.abs().sort_values().index)

        fig, ax = plt.subplots()
        bars = ax.barh(coef.index, coef.values)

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
    
    elif algorithm == "knn":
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
            ax.axhline(yq_pred, color="red", linewidth=2, label=f"Pred = {yq_pred:.2f}€")

            # if we know the real value, draw it
            if yq_true is not None:
                yq_true = float(yq_true)
                ax.axhline(yq_true, color="black", linestyle="--", linewidth=2, label=f"Real = {yq_true:.2f}")
                ax.set_title(f"{title} | Erro Absoluto = {abs(yq_true - yq_pred):.2f}")
            else:
                ax.set_title(title)

            ax.set_xlabel("Vizinho (distância)")
            ax.set_ylabel("y do vizinho (€)")
            ax.legend()

        # single entry mode, we do not have the real value (y_true)
        if y_test is None:
            fig, ax = plt.subplots(figsize=(12, 4))
            draw_explanation(ax, X_test, None, f"KNN: {k} vizinhos")
            plt.tight_layout()

        # here we do have the reals values, so show the best and worst prediction along with the real values
        else:
            y_test_arr = np.asarray(y_test)

            y_pred_all = reg.predict(X_test)
            errors = np.abs(y_test_arr - y_pred_all)

            best_pos = int(np.argmin(errors))
            worst_pos = int(np.argmax(errors))

            x_best = X_test.iloc[[best_pos]]
            y_best = y_test_arr[best_pos]

            x_worst = X_test.iloc[[worst_pos]]
            y_worst = y_test_arr[worst_pos]

            fig, axes = plt.subplots(nrows=2, ncols=1, figsize=(12, 9))

            # draw both graps in the same image
            draw_explanation(axes[0], x_best, y_best, f"Melhor previsão (k={k})")
            draw_explanation(axes[1], x_worst, y_worst, f"Pior previsão (k={k})")

            plt.tight_layout()

    plt.savefig("backend/output/result.svg")

def analyse(algorithm, parameterValues):
    """Uses the chosen algorithm to analyse the entry provided in parameterValues, estimating the possible revenue value.

    Parameters
    ----------
    algorithm: the name of the used algorithm
    parameterValues: a list with the integer entries that represent the values of the parameter columns in order

    Returns
    ----------
    predicted_value: the estimated value by the algorithm
    """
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
    visualize(algorithm, reg, X, X, y, probe_encoded)

    cairosvg.svg2png(url="backend/output/result.svg", write_to="backend/output/result.png")

    return predicted_value

def test(algorithm, testSize=0.3, splitSeed=random.randrange(4294967295)):
    """Tests the chosen algorithm with the existing dataset, returning the algorithm statistics.

    Parameters
    ----------
    algorithm: the name of the used algorithm
    testSize: the fraction of the entries that will be used for testing
    splitSeed: the seed that will be used to split the dataset into training/testing

    Returns
    ----------
    A list of:
    meanError: the mean of the error between the predicted and the actual values
    meanSquaredError: the squared mean of the error between the predicted and the actual values
    medianError: the median of the error between the predicted and the actual values
    rSquared: the r^2 value of the estimated values
    splitSeed: the seed used for the dataset spliting
    """
    features, X, y = load_data()

    # if target is categorical, encode it
    label_encoder = None
    if y.dtype == "object":
        label_encoder = LabelEncoder()
        y = label_encoder.fit_transform(y)
    
    # encode the categorical columns as well
    categorical_cols = X.select_dtypes(include=['object', 'string']).columns
    X = pd.get_dummies(X, columns=categorical_cols)

    # split data
    splitSeed = splitSeed%4294967295
    testSize = min(max(testSize, 0.0), 0.9)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=testSize, random_state=splitSeed)

    # select the algorithm
    reg = getAlgorithm(algorithm)

    # train it
    reg.fit(X_train, y_train)

    # test it
    y_pred = reg.predict(X_test)

    # return the regression metrics
    # MAE is the average of the absolute differences between the predicted values and the true values in the used units, the lower the better (for example MAE = 0.5 means that on average the predictions are 0.5 euros away from the truth)
    # MSE is the same as above but squares the differences, penalizes larger errors much more, its units are euros^2 (not sure how useful this one will be)
    # MAE is the average of the absolute differences between the predicted values and the true values in the used units, similar to the mean error but way less sensitive to outliers
    # R^2 is the coefficient of determination, the closer it is to 1 the more perfect the model predictions are, if 0 then the model is not better than always predicting the mean of the y values, if <0 then the model is worse than always predicting the mean (basically useless)
    meanError = mean_absolute_error(y_test, y_pred)
    meanSquaredEror = mean_squared_error(y_test, y_pred)
    medianError = median_absolute_error(y_test, y_pred)
    rSquared = r2_score(y_test, y_pred)

    # save the visualization image for the frontend to display
    visualize(algorithm, reg, X, X_train, y_train, X_test, y_test)

    cairosvg.svg2png(url="backend/output/result.svg", write_to="backend/output/result.png")

    return [meanError, meanSquaredEror, medianError, rSquared, splitSeed]
