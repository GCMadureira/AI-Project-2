# Import necessary libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, accuracy_score

# Example classifiers from scikit-learn
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

import sys

# script parameters
DATASET_PATH = "datasets/SP1.csv"                    # the name of the dataset to use
TARGET_COLUMN = "FTR"                       # name of the column to predict
INCLUDED_COLUMNS = []                       # names of the columns included in the training, empty to include everything
EXCLUDED_COLUMNS = ["Div", "Date", "Time"]  # names of the columns excluded in the training, empty to exclude nothing
ALGORITHM = "logistic"                      # choose and algorithm (for now from these ones): "logistic", "random_forest", "svm"
TEST_SIZE = 0.30                            # fraction of the entries to be used as a test dataset
SPLIT_SEED = 42                             # fixed seed to always split the entries the same way

# change this if needed to load the data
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

    # split data
    if mode == "test":
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=TEST_SIZE, random_state=SPLIT_SEED)
    else:
        X_train = X
        y_train = y

    # select the algorithm
    if ALGORITHM == "logistic":
        clf = LogisticRegression(max_iter=1000)
    elif ALGORITHM == "random_forest":
        clf = RandomForestClassifier()
    elif ALGORITHM == "svm":
        clf = SVC()
    else:
        raise ValueError("Unknown algorithm.")

    # train it
    clf.fit(X_train, y_train)

    if mode == "test":
        # test it
        y_pred = clf.predict(X_test)

        if label_encoder is not None:
            # convert predictions and true labels back to the original categories if needed
            y_pred_labels = label_encoder.inverse_transform(y_pred)
            y_test_labels = label_encoder.inverse_transform(y_test)
        else:
            y_pred_labels = y_pred
            y_test_labels = y_test

        print("Accuracy:", accuracy_score(y_test_labels, y_pred_labels))
        print("Predicted labels:", y_pred_labels)
        print("Actual labels:   ", y_test_labels.values)
        print("Classification Report:\n", classification_report(y_test_labels, y_pred_labels, zero_division=0))
    elif mode == "probe":
        # Get the raw feature names from training (before encoding)
        if len(INCLUDED_COLUMNS) != 0:
            X_raw_columns = [feature for feature in features if feature in INCLUDED_COLUMNS]
        if len(EXCLUDED_COLUMNS) != 0:
            X_raw_columns = [feature for feature in features if feature not in EXCLUDED_COLUMNS]

        # Check that probe entry matches original features
        if len(entry) != len(X_raw_columns):
            raise Exception(f"Probe entry length {len(entry)} doesn't match required raw features {len(X_raw_columns)}")

        # Build DataFrame as a new row, with real column names
        probe_df = pd.DataFrame([entry], columns=X_raw_columns)

        # Apply get_dummies, just like the training data
        probe_encoded = pd.get_dummies(probe_df)
        # Align columns to training data (X)
        probe_encoded = probe_encoded.reindex(columns=X.columns, fill_value=0)

        # Predict
        predicted_class = clf.predict(probe_encoded)[0]
        probabilities = clf.predict_proba(probe_encoded)[0]
        if label_encoder is not None:
            predicted_label = label_encoder.inverse_transform([predicted_class])[0]
            print("Predicted label:", predicted_label)
            for class_code, prob in zip(clf.classes_, probabilities):
                class_label = label_encoder.inverse_transform([class_code])[0]
                print(f"Class {class_label}: {prob:.4f}")
        else:
            print("Predicted value:", predicted_class)
            for class_name, prob in zip(clf.classes_, probabilities):
                print(f"Class {class_name}: {prob:.4f}")

        confidence = probabilities.max()
        print(f"Confidence: {confidence:.4f}")



if __name__ == '__main__':
    main()