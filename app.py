import streamlit as st
import requests
import pandas as pd
import pathlib
import matplotlib.pyplot as plt
from wordcloud import WordCloud
import mlflow
import joblib
import re
import nltk
import numpy as np
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import matplotlib.dates as mdates
from io import BytesIO
import base64
import plotly.graph_objects as go
import plotly.express as px

# Download necessary NLTK data
try:
    nltk.data.find('corpora/stopwords')
    nltk.data.find('corpora/wordnet')
except LookupError:
    nltk.download('stopwords')
    nltk.download('wordnet')

# Set up MLflow tracking URI (update with your actual URI)
MLFLOW_TRACKING_URI = "http://127.0.0.1:8080"

# Define the preprocessing function
def preprocess_comment(comment):
    """Apply preprocessing transformations to a comment."""
    try:
        # Convert to lowercase
        comment = comment.lower()

        # Remove trailing and leading whitespaces
        comment = comment.strip()

        # Remove newline characters
        comment = re.sub(r'\n', ' ', comment)

        # Remove non-alphanumeric characters, except punctuation
        comment = re.sub(r'[^A-Za-z0-9\s!?.,]', '', comment)

        # Remove stopwords but retain important ones for sentiment analysis
        stop_words = set(stopwords.words('english')) - {'not', 'but', 'however', 'no', 'yet'}
        comment = ' '.join([word for word in comment.split() if word not in stop_words])

        # Lemmatize the words
        lemmatizer = WordNetLemmatizer()
        comment = ' '.join([lemmatizer.lemmatize(word) for word in comment.split()])
        
        # Return comment
        return comment
    except Exception as e:
        st.error(f"Error in preprocessing comment: {e}")
        return comment

# Load the model and vectorizer
def load_model_and_vectorizer(vectorizer_path: str):

    try:
        # set the mlflow tracking uri
        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

        # get model name
        registered_model_name = 'yt_chrome_plugin_model'
        model_version = "latest"
        model_path = f"models:/{registered_model_name}/{model_version}"

        # load the latest model from model registry
        model = mlflow.sklearn.load_model(model_path)
        
        # Load vectorizer
        vectorizer = joblib.load(vectorizer_path)
        
        return model, vectorizer
    except Exception as e:
        st.error(f"Failed to load model: {str(e)}")
        st.stop()

# Fetch YouTube comments
def fetch_youtube_comments(video_id, api_key, max_comments=500):
    comments = []
    page_token = ""
    
    while len(comments) < max_comments:
        url = f"https://www.googleapis.com/youtube/v3/commentThreads"
        params = {
            "part": "snippet",
            "videoId": video_id,
            "maxResults": 100,
            "pageToken": page_token,
            "key": api_key
        }
        
        response = requests.get(url, params=params)
        data = response.json()
        
        if response.status_code != 200:
            st.error(f"YouTube API error: {data.get('error', {}).get('message', 'Unknown error')}")
            return comments
            
        if "items" in data:
            for item in data["items"]:
                comment_text = item["snippet"]["topLevelComment"]["snippet"]["textOriginal"]
                timestamp = item["snippet"]["topLevelComment"]["snippet"]["publishedAt"]
                author_id = item["snippet"]["topLevelComment"]["snippet"].get("authorChannelId", {}).get("value", "Unknown")
                
                comments.append({
                    "text": comment_text,
                    "timestamp": timestamp,
                    "authorId": author_id
                })
                
        page_token = data.get("nextPageToken", "")
        if not page_token or len(comments) >= max_comments:
            break
            
    return comments[:max_comments]

# Generate sentiment predictions
def get_sentiment_predictions(comments, model, vectorizer):
    if not comments:
        return []
    
    # Preprocess comments
    preprocessed_comments = [preprocess_comment(comment["text"]) for comment in comments]
    
    # Transform comments
    transformed_comments = vectorizer.transform(preprocessed_comments)
    
    # Make predictions
    predictions = model.predict(transformed_comments)
    
    # Format results
    results = []
    for i, comment in enumerate(comments):
        results.append({
            "comment": comment["text"],
            "sentiment": str(predictions[i]),
            "timestamp": comment["timestamp"]
        })
    
    return results

# Generate pie chart
def generate_pie_chart(sentiment_counts):
    labels = ['Positive', 'Neutral', 'Negative']
    sizes = [
        int(sentiment_counts.get('1', 0)),
        int(sentiment_counts.get('0', 0)), 
        int(sentiment_counts.get('-1', 0))
    ]
    
    if sum(sizes) == 0:
        st.warning("No sentiment data available for chart")
        return None
        
    colors = ['#36A2EB', '#C9CBCF', '#FF6384']
    
    fig = go.Figure(data=[go.Pie(
        labels=labels,
        values=sizes,
        marker=dict(colors=colors),
        textinfo='percent',
        hoverinfo='label+value',
        textfont=dict(size=14, color='white'),
        hole=0.6
    )])
    
    fig.update_layout(
        showlegend=True,
        width=400,
        height=400,
        margin=dict(t=0, b=0, l=0, r=0),
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)'
    )
    
    return fig

# Generate word cloud
def generate_wordcloud(comments):
    if not comments:
        return None
    
    # Preprocess comments
    preprocessed_comments = [preprocess_comment(comment) for comment in comments]
    
    # Combine all comments
    text = ' '.join(preprocessed_comments)
    
    if not text.strip():
        st.warning("No text available for word cloud")
        return None
    
    # Generate word cloud
    wordcloud = WordCloud(
        width=800,
        height=400,
        background_color='black',
        colormap='Blues',
        stopwords=set(stopwords.words('english')),
        collocations=False,
        min_font_size=10
    ).generate(text)
    
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.imshow(wordcloud, interpolation='bilinear')
    ax.axis('off')
    plt.tight_layout()
    
    return fig

# Generate trend graph
def generate_trend_graph(sentiment_data):
    if not sentiment_data:
        return None
    
    # Convert to DataFrame
    df = pd.DataFrame(sentiment_data)
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    df['sentiment'] = df['sentiment'].astype(int)
    
    # Set timestamp as index
    df.set_index('timestamp', inplace=True)
    
    # Resample monthly
    monthly_counts = df.resample('M')['sentiment'].value_counts().unstack(fill_value=0)
    
    # Calculate percentages
    monthly_totals = monthly_counts.sum(axis=1)
    monthly_percentages = (monthly_counts.T / monthly_totals).T * 100
    
    # Ensure all sentiment columns exist
    for sentiment_value in [-1, 0, 1]:
        if sentiment_value not in monthly_percentages.columns:
            monthly_percentages[sentiment_value] = 0
    
    # Sort columns
    monthly_percentages = monthly_percentages[[-1, 0, 1]]
    
    # Plot
    fig, ax = plt.subplots(figsize=(12, 6))
    
    colors = {-1: 'red', 0: 'gray', 1: 'green'}
    labels = {-1: 'Negative', 0: 'Neutral', 1: 'Positive'}
    
    for sentiment_value in [-1, 0, 1]:
        ax.plot(
            monthly_percentages.index,
            monthly_percentages[sentiment_value],
            marker='o',
            linestyle='-',
            label=labels[sentiment_value],
            color=colors[sentiment_value]
        )
    
    ax.set_title('Monthly Sentiment Percentage Over Time')
    ax.set_xlabel('Month')
    ax.set_ylabel('Percentage of Comments (%)')
    ax.grid(True)
    ax.legend()
    
    # Format dates
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
    ax.xaxis.set_major_locator(mdates.AutoDateLocator(maxticks=12))
    plt.xticks(rotation=45)
    plt.tight_layout()
    
    return fig

# Main Streamlit app
def main():
    st.set_page_config(
        page_title="YouTube Comment Analyzer",
        page_icon="📊",
        layout="wide"
    )
    
    # Custom CSS for dark theme
    st.markdown("""
    <style>
        .stApp {
            background-color: #1e1e1e;
            color: #f1f1f1;
        }
        .metric-card {
            background-color: #444;
            border-radius: 8px;
            padding: 15px;
            margin: 10px 0;
        }
        .metric-title {
            font-size: 14px;
            color: #cccccc;
            margin-bottom: 5px;
        }
        .metric-value {
            font-size: 24px;
            font-weight: bold;
            color: #ffffff;
        }
        .section-title {
            color: #0099ff;
            font-weight: bold;
            margin: 20px 0 10px 0;
            font-size: 20px;
        }
        .comment-item {
            background-color: #444;
            border-radius: 4px;
            padding: 10px;
            margin: 8px 0;
        }
        .comment-text {
            margin-bottom: 5px;
        }
        .comment-sentiment {
            font-weight: bold;
        }
        .positive { color: #4CAF50; }
        .neutral { color: #FFC107; }
        .negative { color: #F44336; }
    </style>
    """, unsafe_allow_html=True)
    
    st.title("📊 YouTube Comment Analyzer")
    
    # Input section
    with st.sidebar:
        st.header("Configuration")
        youtube_url = st.text_input("YouTube Video URL", "https://www.youtube.com/watch?v=dQw4w9WgXcQ")
        api_key = st.text_input("YouTube API Key", type="password", 
                               help="Get your API key from Google Cloud Console")
        max_comments = st.slider("Max Comments to Analyze", 50, 500, 200, 50)
        analyze_btn = st.button("Analyze Comments")
    
    # Main content
    if analyze_btn:
        if not api_key:
            st.error("Please provide a YouTube API key")
            return
            
        # Extract video ID
        video_id_match = re.search(r'(?:v=|\/)([0-9A-Za-z_-]{11}).*', youtube_url)
        if not video_id_match:
            st.error("Invalid YouTube URL. Please provide a valid watch URL.")
            return
            
        video_id = video_id_match.group(1)
        st.info(f"Analyzing video ID: {video_id}")
        
        # Making paths
        root_dir = pathlib.Path(__file__).parent.parent
        model_dir = root_dir / "models"
        vectorizer_path = model_dir / "tfidf_vectorizer.joblib"

        # Load model
        with st.spinner("Loading sentiment analysis model..."):
            try:
                model, vectorizer = load_model_and_vectorizer(vectorizer_path)
            except Exception as e:
                st.error(f"Failed to load model: {str(e)}")
                return
        
        # Fetch comments
        with st.spinner(f"Fetching up to {max_comments} comments..."):
            comments = fetch_youtube_comments(video_id, api_key, max_comments)
            
            if not comments:
                st.warning("No comments found for this video.")
                return
                
            st.success(f"Successfully fetched {len(comments)} comments")
        
        # Analyze sentiments
        with st.spinner("Performing sentiment analysis..."):
            predictions = get_sentiment_predictions(comments, model, vectorizer)
            
            if not predictions:
                st.error("Failed to get sentiment predictions")
                return
        
        # Calculate metrics
        sentiment_counts = {"1": 0, "0": 0, "-1": 0}
        sentiment_data = []
        total_sentiment_score = 0
        
        for item in predictions:
            sentiment = item["sentiment"]
            sentiment_counts[sentiment] += 1
            sentiment_data.append({
                "timestamp": item["timestamp"],
                "sentiment": int(sentiment)
            })
            total_sentiment_score += int(sentiment)
        
        total_comments = len(comments)
        unique_commenters = len(set([c["authorId"] for c in comments]))
        total_words = sum([len(c["text"].split()) for c in comments])
        avg_word_length = total_words / total_comments if total_comments > 0 else 0
        avg_sentiment_score = total_sentiment_score / total_comments if total_comments > 0 else 0
        normalized_sentiment_score = ((avg_sentiment_score + 1) / 2) * 10
        
        # Display metrics
        st.markdown('<div class="section-title">Comment Analysis Summary</div>', unsafe_allow_html=True)
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-title">Total Comments</div>
                <div class="metric-value">{total_comments}</div>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-title">Unique Commenters</div>
                <div class="metric-value">{unique_commenters}</div>
            </div>
            """, unsafe_allow_html=True)
        
        with col3:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-title">Avg Comment Length</div>
                <div class="metric-value">{avg_word_length:.1f} words</div>
            </div>
            """, unsafe_allow_html=True)
        
        with col4:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-title">Avg Sentiment Score</div>
                <div class="metric-value">{normalized_sentiment_score:.1f}/10</div>
            </div>
            """, unsafe_allow_html=True)
        
        # Sentiment distribution
        st.markdown('<div class="section-title">Sentiment Analysis Results</div>', unsafe_allow_html=True)
        
        col1, col2 = st.columns([1, 2])
        
        with col1:
            st.markdown("### Sentiment Distribution")
            st.write(f"- Positive: {sentiment_counts['1']} comments")
            st.write(f"- Neutral: {sentiment_counts['0']} comments")
            st.write(f"- Negative: {sentiment_counts['-1']} comments")
        
        with col2:
            fig = generate_pie_chart(sentiment_counts)
            if fig:
                st.plotly_chart(fig)

        
        # Sentiment trend
        st.markdown('<div class="section-title">Sentiment Trend Over Time</div>', unsafe_allow_html=True)
        fig = generate_trend_graph(sentiment_data)
        if fig:
            st.pyplot(fig)
        
        # Word cloud
        st.markdown('<div class="section-title">Comment Word Cloud</div>', unsafe_allow_html=True)
        fig = generate_wordcloud([c["text"] for c in comments])
        if fig:
            st.pyplot(fig)
        
        # Top comments
        st.markdown('<div class="section-title">Top Comments with Sentiments</div>', unsafe_allow_html=True)
        
        # Sort by sentiment (positive first, then neutral, then negative)
        sorted_predictions = sorted(
            predictions, 
            key=lambda x: (-int(x["sentiment"]), len(x["comment"])),
            reverse=True
        )
        
        for i, item in enumerate(sorted_predictions[:25]):
            sentiment = item["sentiment"]
            sentiment_class = ""
            if sentiment == "1":
                sentiment_class = "positive"
            elif sentiment == "0":
                sentiment_class = "neutral"
            else:
                sentiment_class = "negative"
                
            st.markdown(f"""
            <div class="comment-item">
                <div class="comment-text">{i+1}. {item['comment']}</div>
                <div class="comment-sentiment {sentiment_class}">Sentiment: {sentiment}</div>
            </div>
            """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()