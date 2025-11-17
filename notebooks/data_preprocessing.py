# Importing necessary libraries
from typing import Dict, Tuple
import pandas as pd
import pathlib
import logging
import re
import emoji
import json

import nltk
from sklearn.model_selection import train_test_split

# Downloading stopwords - In CI/CD downloading this is a crucia step
nltk.download('stopwords')
from nltk.corpus import stopwords

# Downloading wordnet
nltk.download('wordnet')
from nltk.stem import WordNetLemmatizer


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


# Loading Dataset
def load_data(data_path: pathlib.Path, chat_words_path: pathlib.Path) -> Tuple[pd.DataFrame, Dict[str, str]]:
    """
    Loads a CSV file from the given path into a pandas DataFrame.
    """
    logger = logging.getLogger(__file__)
    logger.debug(msg=f"Loading the data from {data_path}")

    # Open the file and read it into a DataFrame
    with open(data_path, 'r', encoding='utf-8') as f:
        df = pd.read_csv(filepath_or_buffer=f)
    
    with open(chat_words_path, 'r') as f:
        chat_words = json.load(f)
    
    return df.dropna(how="any"), chat_words


# Preprocessing functions
# Lowercasing
def lowercase_comments(df: pd.DataFrame) -> pd.DataFrame:
    """
    Lowercasing the comments.
    """
    logger = logging.getLogger(name=__file__)
    logger.debug(msg="Lowercasing the comments")
    
    df["comment"] = df["comment"].astype(dtype=str).str.lower() # Defining the str type explicitely because some comments only contains numbers
    return df

# Removing whitespaces
def remove_whitespaces(df: pd.DataFrame) -> pd.DataFrame:
    """
    Removes excessive whitespaces from the 'comment' column.
    """
    logger = logging.getLogger(name=__file__)
    logger.debug("Removing whitespaces from the comments")

    # Drop rows whose comment is empty or only whitespace
    df = df[df['comment'].str.strip().astype(bool)] # If string is empty (or contains white spaces only) it gets converted to false else true

    # Replace newlines with a single space
    df['comment'] = df['comment'].str.replace(r'\n+', ' ', regex=True)

    # Strip leading/trailing spaces
    df['comment'] = df['comment'].str.strip()

    # Collapse multiple internal spaces into one
    df['comment'] = df['comment'].str.replace(r'\s+', ' ', regex=True)

    return df

# Removing HTML tags
def remove_html_tags(df: pd.DataFrame) -> pd.DataFrame:
    """
    Removing HTML tags from `comment` column
    """
    logger = logging.getLogger(name=__file__)
    logger.debug("Removing HTML Tags from the dataset")

    html_pattern = re.compile('<.*?>')
    df["comment"] = df["comment"].apply(lambda tweet: re.sub(html_pattern, '', tweet))

    return df

# Removing Links and URL's
def remove_urls(df: pd.DataFrame) -> pd.DataFrame:
    """
    Removing links and url's from `comment` column
    """
    logger = logging.getLogger(name=__file__)
    logger.debug("Removing links and URL's from the dataset")

    url_pattern = re.compile(r'https?://\S+|www\.\S+')
    df["comment"] = df["comment"].apply(lambda tweet: re.sub(url_pattern, r'', tweet))

    return df

# Removing non alpha values
def remove_nonalphan(df: pd.DataFrame) -> pd.DataFrame:
    """
    Removing non-alpha values (non-english characters and puncutuations) from `comment` column
    """
    logger = logging.getLogger(name=__file__)
    logger.debug("Removing non-alpha characters")

    df["comment"] = df["comment"].apply(lambda comment: re.sub(r'[^A-Za-z\s]', '', comment))
    return df

# Removing stop words except - {'not', 'but', 'however', 'no', 'yet'} which defines negative sentiment
def remove_stopwords(df: pd.DataFrame) -> pd.DataFrame:
    """
    Removing stopwords except - {'not', 'but', 'however', 'no', 'yet'} which defines negative sentiment
    """
    logger = logging.getLogger(name=__file__)
    logger.debug("Removing stopwords while retaining sentiment-relevant words")

    stop_words = set(stopwords.words('english')) - {'not', 'but', 'however', 'no', 'yet'}  # type: ignore
    df["comment"] = df["comment"].apply(lambda comment: ' '.join([word for word in comment.split() if word not in stop_words]))

    return df

# Replacing emojis with there textual representation 
def replace_emojis(df: pd.DataFrame) -> pd.DataFrame:
    """
    Replacing emojis with there textual representation using emoji library 
    """
    logger = logging.getLogger(name=__file__)
    logger.debug("Replacing emojis with there textual representation from the dataset")

    df["comment"] = df["comment"].apply(lambda tweet: emoji.demojize(tweet))
    return df

# Handling chat words
def handle_chatwords(comment: str, chat_words_map: Dict[str, str]) -> str:
    """
    Replacing chat words with there complete form
    """

    tweet_words = comment.split()
    for idx, word in enumerate(tweet_words):
        if word in chat_words_map.keys():
            tweet_words[idx] = chat_words_map[word]
        else: 
            pass  # No-op if not found
    return " ".join(tweet_words)
    
# Lammatizing the words
def lemmatize_comment(comment: str) -> str:
    """
    Lemmatizing the words of a comment
    """
    lemmatizer = WordNetLemmatizer()
    return ' '.join([lemmatizer.lemmatize(word) for word in comment.split()])

# Normalization Functions
def normalize(df: pd.DataFrame, chat_words_map: Dict[str, str]) -> pd.DataFrame:
    """
    Applies the complete preprocessing pipeline to the input DataFrame.
    """
    logger = logging.getLogger(name=__file__)
    logger.debug(msg="Normalizing the comments by applying all the preprocessing steps.")

    # Basic Preprocessing
    df = lowercase_comments(df=df)
    df = remove_whitespaces(df=df)
    df = remove_html_tags(df=df)
    df = remove_urls(df=df)
    df = remove_nonalphan(df=df)
    df = remove_stopwords(df)
    df = replace_emojis(df=df)
    
    # Chat words and lemmatizing
    logger.debug("Replacing the chat words with there full forms in the dataset")
    df["comment"] = df["comment"].apply(lambda comment: handle_chatwords(comment=comment, chat_words_map=chat_words_map))

    logger.debug("Lemmatizing words in the comment")
    df["comment"] = df["comment"].apply(lambda comment: lemmatize_comment(comment=comment))

    return df

def split_data(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Splitting the data into train and test path to avoide data leakage.
    """
    logger = logging.getLogger(name=__file__)
    logger.debug(msg="Splitting the dataframe into train_df and test_df")

    train_df, test_df = train_test_split(
        df,
        test_size=0.2, # Loding from param
        random_state=42, # Loding from param
        stratify=df["sentiment"]
    )

    return (train_df, test_df)

def save_data(train_df: pd.DataFrame, test_df: pd.DataFrame, save_path: pathlib.Path) -> None:
    """
    Saving the train and test dataframe.
    """
    logger = logging.getLogger(name=__file__)
    logger.debug(msg=f"Saving the train and test dataframe at {save_path}")

    # Creating paths if not exists
    save_path.mkdir(parents=True, exist_ok=True)

    # Paths
    save_train_df = save_path / "train_df_interim.csv"
    save_test_df = save_path / "test_df_interim.csv"

    # Saving the data
    train_df.to_csv(path_or_buf=save_train_df, index=False)
    test_df.to_csv(path_or_buf=save_test_df, index=False)


# Main functions
def main() -> None:
    # Logger
    logger = build_logger()
    logger.debug(msg="Created a logger")

    # Creating paths
    logger.debug("Forming paths for loading data")
    home_dir = pathlib.Path(__file__).parent.parent
    data_dir = home_dir / "data"

    # File paths
    data_path = data_dir / "raw" / "youtube_comments.csv"
    chat_words_path = data_dir / "external" / "chat_words_dictonary.json"
    save_path = data_dir / "interim"

    # Loading the dataset
    df, chat_words = load_data(data_path=data_path, chat_words_path=chat_words_path)

    # Splitting the datasets
    train_df, test_df = split_data(df = df)

    # Preprocessing the dataset
    train_df = normalize(train_df, chat_words)
    test_df = normalize(test_df, chat_words)

    # Saving the datasets
    save_data(train_df=train_df, test_df=test_df, save_path=save_path)

if __name__ == "__main__":
    main()