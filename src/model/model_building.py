# Import required libraries
import numpy as np
import pandas as pd
import dask.dataframe as dd
import pathlib
import joblib
import yaml
import logging
import lightgbm as lgb

# logging configuration
logger = logging.getLogger('model_building')
logger.setLevel('DEBUG')

console_handler = logging.StreamHandler()
console_handler.setLevel('DEBUG')

file_handler = logging.FileHandler('model_building_errors.log')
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
        logger.debug('Data loaded and NaNs filled from %s', file_path)
        return df
    except pd.errors.ParserError as e:
        logger.error('Failed to parse the CSV file: %s', e)
        raise
    except Exception as e:
        logger.error('Unexpected error occurred while loading the data: %s', e)
        raise

def train_lgbm(X_train: np.ndarray, y_train: np.ndarray, learning_rate: float, max_depth: int, n_estimators: int) -> lgb.LGBMClassifier:
    """Train a LightGBM model."""
    try:
        best_model = lgb.LGBMClassifier(
            objective='multiclass',
            num_class=3,
            metric="multi_logloss",
            is_unbalance=True,
            class_weight="balanced",
            reg_alpha=0.1,  # L1 regularization
            reg_lambda=0.1,  # L2 regularization
            learning_rate=learning_rate,
            max_depth=max_depth,
            n_estimators=n_estimators
        )
        best_model.fit(X_train, y_train)
        logger.debug('LightGBM model training completed')
        return best_model
    except Exception as e:
        logger.error('Error during LightGBM model training: %s', e)
        raise

def main():
    try:
        # Get root directory and resolve the path for params.yaml
        root_dir = pathlib.Path(__file__).parent.parent.parent.resolve()
        params_path = root_dir / 'params.yaml'
        data_path = root_dir / 'data' / 'processed'
        model_path = root_dir / 'models'
        model_path.mkdir(parents=True, exist_ok=True)

        # Load parameters from the root directory
        params = load_params(params_path)
        max_features = params['model_building']['max_features']
        learning_rate = params['model_building']['learning_rate']
        max_depth = params['model_building']['max_depth']
        n_estimators = params['model_building']['n_estimators']

        # Load the preprocessed training data from the interim directory
        train_data = load_data(data_path / 'tfidf_train.csv')
        X_train = train_data.iloc[:, 1:-1].values
        y_train = train_data['category'].values

        # Train the LightGBM model using hyperparameters from params.yaml
        best_model = train_lgbm(X_train, y_train, learning_rate, max_depth, n_estimators)

        # Save the trained model in the root directory
        joblib.dump(best_model, model_path / 'lgbm_model.joblib')
        logger.info('LightGBM model saved to %s', model_path / 'lgbm_model.joblib')

    except Exception as e:
        logger.error('Failed to complete the feature engineering and model building process: %s', e)
        print(f"Error: {e}")

if __name__ == '__main__':
    main()