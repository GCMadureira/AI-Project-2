# Import necessary libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, accuracy_score

# Example classifiers from scikit-learn
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

# script parameters
DATASET_PATH = "datasets/SP1.csv"           # the name of the dataset to use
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

    return X,y


def main():
    X,y = load_data()
    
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
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=TEST_SIZE, random_state=SPLIT_SEED)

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

if __name__ == '__main__':
    main()


