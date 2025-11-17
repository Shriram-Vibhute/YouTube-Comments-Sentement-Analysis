# Importing necessary libraries
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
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


# Loading Dataset - loading from processed 
def load_data(data_path: pathlib.Path) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Loads train and test CSV files from the given path into pandas DataFrames.
    Returns cleaned DataFrames with any rows containing NaN values dropped.
    """
    logger = logging.getLogger(__file__)
    logger.debug(msg=f"Loading train and test datasets from {data_path}")

    # Construct file paths
    train_df_path = data_path / "train_df_interim.csv"
    test_df_path = data_path / "test_df_interim.csv"

    # Read CSV files into DataFrames
    with open(train_df_path, 'r') as f:
        train_df = pd.read_csv(filepath_or_buffer=f)
    with open(test_df_path, 'r') as f:
        test_df = pd.read_csv(filepath_or_buffer=f)

    # Drop rows with any missing values
    return (train_df.dropna(how="any"), test_df.dropna(how="any"))


# Feature Engineering
def feature_encoding(train_df: pd.DataFrame, test_df: pd.DataFrame, feature_encoder: str, ngram_range: Tuple[int, int]) -> Tuple[CountVectorizer, pd.DataFrame, pd.DataFrame]:
    """
    Converts text comments into numerical features using either Bag-of-Words or TF-IDF encoding.
    Returns the fitted vectorizer and transformed train/test DataFrames.
    """
    logger = logging.getLogger(__file__)
    logger.debug(msg=f"Encoding comments using {feature_encoder} with ngram_range={ngram_range}")

    # Initialize the appropriate vectorizer
    if feature_encoder == "bag_of_words_encoder":
        vectorizer = CountVectorizer(max_features=250, ngram_range=ngram_range, dtype=np.float64)
    else:
        vectorizer = TfidfVectorizer(max_features=250, ngram_range=ngram_range, dtype=np.float64)
        
    # Fit on training data and transform both train and test sets
    X_train = vectorizer.fit_transform(train_df["comment"]).toarray()
    X_test = vectorizer.transform(test_df["comment"]).toarray()

    # Convert arrays to DataFrames with feature names - MLflow give warning if the columns are in numeric type
    processed_train_df = pd.DataFrame(X_train, columns=vectorizer.get_feature_names_out())
    processed_train_df["sentiment"] = train_df["sentiment"].values
    processed_test_df = pd.DataFrame(X_test, columns=vectorizer.get_feature_names_out())
    processed_test_df["sentiment"] = test_df["sentiment"].values

    # Ensure all feature columns are float64 - MLflow give warning, if there are null values in your data then the dtype of all the values should be float64 (mlflow impicite nan conversion)
    processed_train_df = processed_train_df.astype({col: "float64" for col in processed_train_df.columns})
    processed_test_df = processed_test_df.astype({col: "float64" for col in processed_test_df.columns})

    return (vectorizer, processed_train_df, processed_test_df)


# Model Training
def train_model(processed_train_df: pd.DataFrame, **params) -> RandomForestClassifier:
    """
    Trains a Random Forest Classifier on the processed training data.
    Returns the fitted model.
    """
    logger = logging.getLogger(__file__)
    logger.debug(msg=f"Training Random Forest Classifier with params: {params}")

    # Separate features and target
    X_train, y_train = processed_train_df.drop(columns="sentiment"), processed_train_df["sentiment"]

    # Initialize and train the model
    model = RandomForestClassifier(
        n_estimators=params["n_estimators"], 
        max_depth=params["max_depth"]
    )
    model.fit(X_train, y_train)

    return model


def main() -> None:
    # Initialize logger
    logger = build_logger()

    # Configure MLflow tracking
    logger.debug(msg="Setting MLflow tracking URI and experiment name")
    mlflow.set_tracking_uri(uri="http://127.0.0.1:8080")
    mlflow.set_experiment("Experiment 2 - Best Feature Encoding Technique")

    # Define data paths
    logger.debug("Constructing data paths")
    home_dir = pathlib.Path(__file__).parent.parent
    data_dir = home_dir / "data"
    data_path = data_dir / "interim"

    # Load datasets
    train_df_interim, test_df_interim = load_data(data_path=data_path)

    # Define parameter search space
    logger.debug("Constructing parameter search space")
    feature_encoders = ["bag_of_words_encoder", "tfidf_encoder"]
    ngram_ranges = [(1, 1), (1, 2), (1, 3)]
    n_estimators = 250
    max_depth = 8

    with mlflow.start_run():
        for feature_encoder in feature_encoders:
            for ngram_range in ngram_ranges:
                with mlflow.start_run(nested=True):
                    # Log experiment metadata
                    mlflow.set_tag("experiment_type", "Best feature encoding with tokenization technique")
                    mlflow.set_tag("model_type", "RandomForestClassifier")
                    mlflow.set_tag("description", "Finding best feature encoding technique with best tokenization technique")

                    # Log model hyperparameters
                    mlflow.log_param("n_estimators", n_estimators)
                    mlflow.log_param("max_depth", max_depth)

                    # Encode features
                    vectorizer, processed_train_df, processed_test_df = feature_encoding(
                        train_df=train_df_interim, 
                        test_df=test_df_interim, 
                        feature_encoder=feature_encoder, 
                        ngram_range=ngram_range
                    )
                    X_test, y_test = processed_test_df.drop(columns=["sentiment"]), processed_test_df["sentiment"]

                    # Log vectorizer parameters
                    mlflow.log_param("vectorizer_type", feature_encoder)
                    mlflow.log_param("tokenizer_type", str(ngram_range))
                    mlflow.log_param("vectorizer_max_features", vectorizer.max_features)
                    mlflow.log_param("train_test_split_ratio", 0.2)

                    # Train model
                    model = train_model(
                        processed_train_df=processed_train_df, 
                        n_estimators=n_estimators, 
                        max_depth=max_depth
                    )

                    # Log model to MLflow
                    signature = infer_signature(
                        processed_train_df.iloc[:5, :].drop(columns="sentiment"), 
                        processed_train_df.loc[:5, "sentiment"]
                    )
                    mlflow.sklearn.log_model(
                        sk_model=model,
                        signature=signature,
                        name="random_forest_best_feature_encoding_model"
                    )

                    # Evaluate model
                    y_pred = model.predict(X_test)
                    report_dict = classification_report(y_test, y_pred, output_dict=True, zero_division=0) # MLflow warning

                    # Log per-class metrics
                    for class_label in report_dict.keys():
                        if class_label not in ['accuracy', 'macro avg', 'weighted avg']:
                            prefix = f"class_{class_label}"
                            mlflow.log_metric(f"{prefix}_precision", report_dict[class_label]['precision'])
                            mlflow.log_metric(f"{prefix}_recall", report_dict[class_label]['recall'])
                            mlflow.log_metric(f"{prefix}_f1", report_dict[class_label]['f1-score'])
                            mlflow.log_metric(f"{prefix}_support", report_dict[class_label]['support'])
                    
                    # Log overall metrics
                    mlflow.log_metric("accuracy", report_dict['accuracy'])
                    mlflow.log_metric("macro_precision", report_dict['macro avg']['precision'])
                    mlflow.log_metric("macro_recall", report_dict['macro avg']['recall'])
                    mlflow.log_metric("macro_f1", report_dict['macro avg']['f1-score'])
                    mlflow.log_metric("weighted_precision", report_dict['weighted avg']['precision'])
                    mlflow.log_metric("weighted_recall", report_dict['weighted avg']['recall'])
                    mlflow.log_metric("weighted_f1", report_dict['weighted avg']['f1-score'])
                    
                    # Log confusion matrix plot
                    conf_matrix = confusion_matrix(y_test, y_pred)
                    plt.figure(figsize=(8, 8))
                    sns.heatmap(conf_matrix, annot=True, fmt="d", cmap="Blues")
                    plt.xlabel("Predicted")
                    plt.ylabel("Actual")
                    plt.title("Confusion Matrix")
                    plt.savefig("confusion_matrix_best_feature_encoding_model.png")
                    mlflow.log_artifact("confusion_matrix_best_feature_encoding_model.png")
                    plt.close()


if __name__ == "__main__":
    main()