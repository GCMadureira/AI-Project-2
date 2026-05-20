from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_squared_error, mean_absolute_error,  median_absolute_error, r2_score

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.ensemble import GradientBoostingRegressor

from sklearn.inspection import PartialDependenceDisplay

import os
import random
import matplotlib.pyplot as plt
import pandas as pd


DATASET_PATH = os.path.dirname(__file__) + "/../datasets/dados.csv" # the name of the dataset to use
TARGET_COLUMN = "dinheiro_rendido"                                  # name of the column to predict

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
    else:
        raise ValueError("Unknown algorithm.")
    
    return reg

# visualizes the decision process by saving a plot image
def visualize(algorithm, reg, X):
    """Saves the visualization of the algorithm's decision process in a result.svg file. The saved details are different for each algorithm.

    Parameters
    ----------
    algorithm: the name of the used algorithm
    reg: the algorithm instance
    X: a list of lists with each element being an entry in the used dataset
    """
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
    visualize(algorithm, reg, X)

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
    visualize(algorithm, reg, X)

    return [meanError, meanSquaredEror, medianError, rSquared, splitSeed]