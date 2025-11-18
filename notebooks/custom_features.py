# importing necessary libraries
from typing import Tuple, Dict, Any
import numpy as np
import pandas as pd
import pathlib
import spacy
from sklearn.feature_extraction.text import TfidfVectorizer
from imblearn.over_sampling import ADASYN


# Loading Dataset - loading from processed 
def load_data(data_path: pathlib.Path) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Loads train and test CSV files from the given path into pandas DataFrames.
    Returns cleaned DataFrames with any rows containing NaN values dropped.
    """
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
def feature_encoding(train_df: pd.DataFrame, test_df: pd.DataFrame, **params) -> Tuple[TfidfVectorizer, pd.DataFrame, pd.DataFrame]:
    """
    Converts text comments into numerical features using TF-IDF encoding.
    Returns the fitted vectorizer and transformed train/test DataFrames.
    """
    # Initialize the appropriate vectorizer
    vectorizer = TfidfVectorizer(max_features=params["max_features"], ngram_range=params["ngram_range"], dtype=np.float64)
        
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

# Handling imbalance data
def handle_imbalance_data(train_df: pd.DataFrame):
    # Data Imbalance technique
    resampler = ADASYN(random_state=42)

    # Split features and target
    X = train_df.drop(columns="sentiment")
    y = train_df["sentiment"]

    # Apply resampling
    X_res, y_res = resampler.fit_resample(X, y)

    # Re-assemble DataFrame preserving column names
    X_res_df = pd.DataFrame(X_res, columns=X.columns, dtype="float64")
    y_res_series = pd.Series(y_res, name="sentiment", index=X_res_df.index)
    resampled_df = pd.concat([X_res_df, y_res_series], axis=1)

    return resampled_df

# Function to extract custom features
def extract_custom_features(text, nlp) -> Dict[str, Any]:
    doc = nlp(text)
    word_list = [token.text for token in doc]

    # 1. Comment Length (number of characters)
    comment_length = len(text)

    # 2. Total number of words
    word_count = len(word_list)

    # 3. Average Word Length in each comment
    avg_word_length = sum(len(word) for word in word_list) / word_count if word_count > 0 else 0

    # 4. Count of unique words in a comment
    unique_word_count = len(set(word_list))

    # 5. Lexical Diversity - number of unique words per total number of words in a comment
    lexical_diversity = unique_word_count / word_count if word_count > 0 else 0

    # 6. Number of pos tagged words
    pos_count = len([token.pos_ for token in doc])

    # 7. Proportion of each POS Tags
    pos_tags = [token.pos_ for token in doc]
    pos_proportion = {tag: pos_tags.count(tag) / word_count for tag in set(pos_tags)} if word_count > 0 else {}

    return {
        'comment_length': comment_length,
        'word_count': word_count,
        'avg_word_length': avg_word_length,
        'unique_word_count': unique_word_count,
        'lexical_diversity': lexical_diversity,
        'pos_count': pos_count,
        **pos_proportion  # Flattening the POS proportions
    }


# Saving the processed data
def save_data(train_df: pd.DataFrame, test_df: pd.DataFrame, save_path: pathlib.Path) -> None:
    train_df.to_csv(save_path / "custom_featured_train_df.csv", index=False)
    test_df.to_csv(save_path / "custom_featured_test_df.csv", index=False)


# Main function
def main() -> None:
    # Forming the paths
    home_dir = pathlib.Path(__file__).parent.parent
    data_dir = home_dir / "data"
    load_data_path = data_dir / "interim"
    save_data_path = data_dir / "processed"

    # Setting the parameters
    max_features = 1000
    ngram_range = (1, 1)

    # Loading the data
    train_df_interim, test_df_interim = load_data(data_path = load_data_path)

    # Encoding the features
    vectorizer, processed_train_df, processed_test_df = feature_encoding(train_df = train_df_interim, test_df=test_df_interim, max_features=max_features, ngram_range=ngram_range)

    # Handling data imbalance
    resampled_df = handle_imbalance_data(train_df = processed_train_df)

    # Creating custom features in both the datasets
    nlp = spacy.load('en_core_web_sm') # Load the model once

    # Apply the custom feature extraction
    train_custom_features = pd.DataFrame([extract_custom_features(text, nlp) for text in train_df_interim["comment"]])
    test_custom_features = pd.DataFrame([extract_custom_features(text, nlp) for text in test_df_interim["comment"]])

    # Append the dataframe
    custom_featured_train_df = pd.concat([resampled_df, train_custom_features], axis=1)
    custom_featured_test_df = pd.concat([processed_test_df, test_custom_features], axis=1)

    # Save the dataframe
    save_data(train_df=custom_featured_train_df, test_df=custom_featured_test_df, save_path=save_data_path)


if __name__ == "__main__":
    main()