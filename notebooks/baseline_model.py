# Importing necessary libraries
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
import pathlib
import logging
from typing import Tuple
from sklearn.ensemble import RandomForestClassifier
import mlflow
from mlflow.models import infer_signature
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns
import matplotlib.pyplot as plt


# Build Logger
def build_logger() -> logging.Logger:
    """
    Creates and configures a logger that prints to the console.
    The logger name is the current file path, and it logs DEBUG-level messages.
    """
    # Create a logger instance named after this file
    logger = logging.getLogger(__file__)
    logger.setLevel(level=logging.DEBUG)

    # Set up a console handler to output log messages to stdout
    console_handler = logging.StreamHandler()
    console_handler.setLevel(level=logging.DEBUG)

    # Define the format for log messages
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    console_handler.setFormatter(fmt=formatter)

    # Attach the handler to the logger
    logger.addHandler(hdlr=console_handler)

    return logger


# Loading Dataset - loding from processed 
def load_data(data_path: pathlib.Path) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Loads a CSV file from the given path into a pandas DataFrame.
    """
    logger = logging.getLogger(__file__)
    logger.debug(msg=f"Loading the train and test dataset from {data_path}")

    # Datapaths
    train_df_path = data_path / "train_df_interim.csv"
    test_df_path = data_path / "test_df_interim.csv"

    # Open the file and read it into a DataFrame
    with open(train_df_path, 'r') as f:
        train_df = pd.read_csv(filepath_or_buffer=f)
    with open(test_df_path, 'r') as f:
        test_df = pd.read_csv(filepath_or_buffer=f)

    return (train_df.dropna(how="any"), test_df.dropna(how="any"))


# Feature Engineering
def feature_encoding(train_df: pd.DataFrame, test_df: pd.DataFrame) -> Tuple[CountVectorizer, pd.DataFrame, pd.DataFrame]:
    """
    Encoding the comments from text to numerical form using BOW
    """
    logger = logging.getLogger(__file__)
    logger.debug(msg=f"Encoding the comments using bag-of_words")

    # Building the vectorizer
    vectorizer = CountVectorizer(max_features = 50, dtype=np.float64)

    # Transforming the comments
    X_train = vectorizer.fit_transform(train_df["comment"]).toarray()
    X_test = vectorizer.transform(test_df["comment"]).toarray()

    # Convert sparse matrix to dense DataFrame with string column names
    processed_train_df = pd.DataFrame(X_train, columns=vectorizer.get_feature_names_out())
    processed_train_df["sentiment"] = train_df["sentiment"].values
    processed_test_df  = pd.DataFrame(X_test,  columns=vectorizer.get_feature_names_out())
    processed_test_df["sentiment"] = test_df["sentiment"].values

    # Changing the datatype
    processed_train_df = processed_train_df.astype({col: "float64" for col in processed_train_df.columns})
    processed_test_df  = processed_test_df.astype({col: "float64" for col in processed_test_df.columns})

    return (vectorizer, processed_train_df, processed_test_df)


# Model Training
def train_model(processed_train_df: pd.DataFrame, **params) -> RandomForestClassifier:
    """
    Building and training Random Forest Classifier as a baseline model
    """
    logger = logging.getLogger(__file__)
    logger.debug(msg=f"Building and training Random Forest Classifier")

    # Splitting the data
    X_train, y_train = processed_train_df.drop(columns="sentiment"), processed_train_df["sentiment"]

    # Training the model
    model = RandomForestClassifier(
                n_estimators=params["n_estimators"], 
                max_depth=params["max_depth"]
            )
    model.fit(X_train, y_train)

    # Returning the model
    return model

def main():
    # Building logger
    logger = build_logger()

    # Set up the MLflow tracking server
    logger.debug(msg="Setting mlflow tracking uri and experiment name")
    mlflow.set_tracking_uri(uri="http://127.0.0.1:8080")
    # Set or create an experiment
    mlflow.set_experiment("Experiment 1 - Baseline Model") # Use set_experiment instead of create_experiment, it will not throw an error even if the experiment has been already created

    # Creating paths
    logger.debug("Forming paths for loading data")
    home_dir = pathlib.Path(__file__).parent.parent
    data_dir = home_dir / "data"
    data_path = data_dir / "interim"

    # Loading dataset
    train_df, test_df = load_data(data_path=data_path)

    # Encoding Features
    vectorizer, processed_train_df, processed_test_df = feature_encoding(train_df=train_df, test_df=test_df)
    X_test, y_test = processed_test_df.drop(columns=["sentiment"]), processed_test_df["sentiment"]

    # Define and train a Random Forest baseline model
    with mlflow.start_run() as run:
        # Setting tags
        mlflow.set_tag("experiment_type", "baseline")
        mlflow.set_tag("model_type", "RandomForestClassifier")
        mlflow.set_tag("description", "Baseline RandomForest model for sentiment analysis using Bag of Words (BoW).")

        # Log parameters for the vectorizer
        mlflow.log_param("vectorizer_type", "CountVectorizer")
        mlflow.log_param("vectorizer_max_features", vectorizer.max_features)
        mlflow.log_param("train_test_split_ratio", 0.2)

        # Logging model parameters
        mlflow.log_param("n_estimators", 25)
        mlflow.log_param("max_depth", 3)

        # Training the model
        model = train_model(processed_train_df=processed_train_df, n_estimators=250, max_depth=8)

        # Build MLflow signature: input is a sparse array of word counts, output is integer label
        signature = infer_signature(processed_train_df.iloc[:5, :].drop(columns="sentiment"), processed_train_df.loc[:5, "sentiment"])
        mlflow.sklearn.log_model(
            sk_model=model,
            signature=signature,
            name="random_forest_baseline_model"
        )

        # Model prediction
        y_pred = model.predict(X_test)

        # Log all metrics for each class
        report_dict = classification_report(y_test, y_pred, output_dict=True, zero_division=0) # Our baseline model is not giving classification of -1 class thats why we are getting a werning of - his warning occurs when calculating precision, recall, or F1-score for a class that has no predicted samples.

        for class_label in report_dict.keys():
            if class_label not in ['accuracy', 'macro avg', 'weighted avg']:
                metrics_prefix = f"{class_label}"
                mlflow.log_metric(key=f"{metrics_prefix}_precision", value=report_dict[class_label]['precision'])
                mlflow.log_metric(key=f"{metrics_prefix}_recall", value=report_dict[class_label]['recall'])
                mlflow.log_metric(key=f"{metrics_prefix}_f1", value=report_dict[class_label]['f1-score'])
                mlflow.log_metric(key=f"{metrics_prefix}_support", value=report_dict[class_label]['support'])
        
        # Log overall metrics
        mlflow.log_metric(f"accuracy", report_dict['accuracy'])
        
        # Log macro averages
        mlflow.log_metric(f"macro_precision", report_dict['macro avg']['precision'])
        mlflow.log_metric(f"macro_recall", report_dict['macro avg']['recall'])
        mlflow.log_metric(f"macro_f1", report_dict['macro avg']['f1-score'])
        
        # Log weighted averages
        mlflow.log_metric(f"weighted_precision", report_dict['weighted avg']['precision'])
        mlflow.log_metric(f"weighted_recall", report_dict['weighted avg']['recall'])
        mlflow.log_metric(f"weighted_f1", report_dict['weighted avg']['f1-score'])
        
        # Confusion matrix plot
        conf_matrix = confusion_matrix(y_test, y_pred)
        plt.figure(figsize=(8, 8))
        sns.heatmap(conf_matrix, annot=True, fmt="d", cmap="Blues")
        plt.xlabel("Predicted")
        plt.ylabel("Actual")
        plt.title("Confusion Matrix")

        # Save and log the confusion matrix plot
        plt.savefig("confusion_matrix_baseline_model.png")
        mlflow.log_artifact("confusion_matrix_baseline_model.png")
    
if __name__ == "__main__":
    main()