# Import required libraries
import numpy as np
import pandas as pd
import os
import pathlib
import joblib
import yaml
import logging
from sklearn.feature_extraction.text import TfidfVectorizer

# logging configuration
logger = logging.getLogger('feature_building')

logger.setLevel('DEBUG')

console_handler = logging.StreamHandler()
console_handler.setLevel('DEBUG')

file_handler = logging.FileHandler('feature_building_errors.log')
file_handler.setLevel('ERROR')

formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
console_handler.setFormatter(formatter)
file_handler.setFormatter(formatter)

logger.addHandler(console_handler)
logger.addHandler(file_handler)

def load_params(params_path: str) -> dict:
    """Load parameters from a YAML file."""
    try:
        with open(params_path, 'r') as file:
            params = yaml.safe_load(file)
        logger.debug('Parameters retrieved from %s', params_path)
        return params
    except FileNotFoundError:
        logger.error('File not found: %s', params_path)
        raise
    except yaml.YAMLError as e:
        logger.error('YAML error: %s', e)
        raise
    except Exception as e:
        logger.error('Unexpected error: %s', e)
        raise

def load_data(file_path: str) -> pd.DataFrame:
    """Load data from a CSV file."""
    try:
        df = pd.read_csv(file_path)
        df.fillna('', inplace=True)  # Fill any NaN values
        logger.debug('Data loaded and NaNs filled from %s', file_path)
        return df
    except pd.errors.ParserError as e:
        logger.error('Failed to parse the CSV file: %s', e)
        raise
    except Exception as e:
        logger.error('Unexpected error occurred while loading the data: %s', e)
        raise

def apply_tfidf(train_data: pd.DataFrame, test_data: pd.DataFrame, max_features: int, ngram_range: tuple, save_path: str) -> tuple[pd.DataFrame, pd.DataFrame]:

    """Apply TF-IDF with ngrams to the data."""
    try:
        vectorizer = TfidfVectorizer(max_features=max_features, ngram_range=tuple(ngram_range))

        X_train = train_data['clean_comment'].values # List
        y_train = train_data.loc[:, ['category']] # DataFrame
        X_test = test_data['clean_comment'].values # List
        y_test = test_data.loc[:, ['category']] # DataFrame

        # Perform TF-IDF transformation
        X_tfidf_train = vectorizer.fit_transform(X_train) # numpy array
        logger.debug(f"TF-IDF transformation complete. Train shape: {X_tfidf_train.shape}")
        X_tfidf_test = vectorizer.transform(X_test) # numpy array
        logger.debug(f"TF-IDF transformation complete. Test shape: {X_tfidf_test.shape}")

        logger.debug('TF-IDF applied with trigrams and data transformed')

        # Save the vectorizer in the root directory
        joblib.dump(vectorizer, save_path / 'tfidf_vectorizer.joblib')
        logger.debug(f"TF-IDF vectorizer saved to {save_path / 'tfidf_vectorizer.joblib'}")
        
        # Get feature names and clean them to avoid special JSON characters
        feature_names = vectorizer.get_feature_names_out()
        clean_feature_names = [f'feature_{i}' for i in range(len(feature_names))]
        
        # Create DataFrames with clean column names
        X_train_df = pd.DataFrame(X_tfidf_train.toarray(), columns=clean_feature_names)
        X_test_df = pd.DataFrame(X_tfidf_test.toarray(), columns=clean_feature_names)

        return pd.concat([X_train_df, y_train], axis=1), pd.concat([X_test_df, y_test], axis=1)

    except Exception as e:
        logger.error('Error during TF-IDF transformation: %s', e)
        raise

def main():
    try:
        # Get the root directory of the project
        root_path = pathlib.Path(__file__).parent.parent.parent
        params_path = root_path / 'params.yaml'
        data_path = root_path / 'data' / 'processed'
        model_save_path = root_path / 'models'
        data_save_path = root_path / 'data' / 'processed'

        # Load data and parameters
        params = load_params(params_path)['model_building']
        train_data = load_data(data_path / 'train_processed.csv')
        test_data = load_data(data_path / 'test_processed.csv')

        # Apply TF-IDF
        train_data, test_data = apply_tfidf(train_data, test_data, params['max_features'], params['ngram_range'], model_save_path)

        # Saving the data
        train_data.to_csv(data_save_path / "tfidf_train.csv")
        test_data.to_csv(data_save_path / "tfidf_test.csv")
    
    except Exception as e:
        logger.error('Unexpected Error: %s', e)
        raise

if __name__ == "__main__":
    main()