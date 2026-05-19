import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_squared_error, mean_absolute_error,  median_absolute_error, r2_score

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.ensemble import GradientBoostingRegressor

from sklearn.inspection import PartialDependenceDisplay

import sys
import os
import numpy as np
import random

import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullLocator, MaxNLocator

from sklearn.tree import export_graphviz
import graphviz

# script parameters
DATASET_PATH = os.path.dirname(__file__) + "/../datasets/dados.csv" # the name of the dataset to use
TARGET_COLUMN = "dinheiro_rendido"                                  # name of the column to predict
INCLUDED_COLUMNS = []                                               # names of the columns included in the training, empty to include everything
EXCLUDED_COLUMNS = []                                               # names of the columns excluded in the training, empty to exclude nothing
ALGORITHM = "gradient"                                                   # choose and algorithm (for now from these ones): "linear", "forest", "gradient"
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
    else:
        raise ValueError("Unknown algorithm.")
    
    return reg

# visualizes the decision process if possible, for some it displays a plot on a new window, for others is saves an image with the decision tree
def visualize(reg, X):
    if ALGORITHM == "linear":
        fig, ax = plt.subplots()
        bars = ax.barh(X.columns, reg.coef_.ravel())

        ax.margins(x=0.2)   # increase or decrease as needed

        ax.set_xlabel("Coefficient Value")
        ax.set_ylabel("Ingredients")

        ax.bar_label(bars, fmt="%.3f", padding=3)
        plt.tight_layout()
        plt.show()
    elif ALGORITHM == "forest":
        # Plot a single tree from the forest
        #TREE_NUM = 0
        #tree = reg.estimators_[TREE_NUM]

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

        ax.set_xlabel("Feature Importance")
        ax.set_ylabel("Ingredients")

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

    # Identify categorical columns (dtype 'object')
    categorical_cols = X.select_dtypes(include=['object', 'string']).columns

    # Encode these columns (using one-hot encoding, which is safe and simple)
    X = pd.get_dummies(X, columns=categorical_cols)

    # split data, for the probe mode just use everything for training
    seed = random.randrange(sys.maxsize)%4294967295
    print("Seed: " + str(seed))
    if mode == "test":
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=TEST_SIZE, random_state=seed)
    else:
        X_train = X
        y_train = y

    # select the algorithm
    reg = getAlgorithm()

    # train it
    reg.fit(X_train, y_train)

    if mode == "test":
        y_pred = reg.predict(X_test)

        #print("Predicted revenue values:", y_pred)
        #print("Actual revenue values:   ", y_test.values)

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
        visualize(reg, X)


if __name__ == '__main__':
    main()