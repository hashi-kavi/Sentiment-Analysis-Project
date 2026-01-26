# Sentiment Analysis Project

A machine learning web application for analyzing sentiment in text data using Natural Language Processing (NLP) techniques. Features a modern, interactive web interface built with Flask and Bootstrap 5.

## Overview

This project implements a sentiment analysis model that classifies text into positive or negative sentiment categories. The model uses a custom bag-of-words approach with comprehensive text preprocessing, and is deployed through an intuitive web interface that allows users to analyze text and upload product images.

**Note**: This repository is an extension of the approach from [dineshpiyasamara's sentiment_analysis_project](https://github.com/dineshpiyasamara/sentiment_analysis_project). I reproduced the training pipeline, created a modern web interface, and documented model limitations discovered during testing.

## Features

### Machine Learning
- **Text Preprocessing Pipeline**: Lowercase conversion, URL removal, punctuation removal, stopword filtering, and Porter Stemming
- **Custom Vectorization**: Bag-of-words implementation using vocabulary filtering (words appearing >10 times)
- **Logistic Regression Model**: Binary classification (Positive/Negative sentiment)
- **Confidence Scoring**: Probability-based confidence metrics for predictions
- **Multi-language Stopwords**: Support for stopwords in 37+ languages

### Web Application
- **Modern UI**: Responsive Bootstrap 5 design with gradient effects and animations
- **Real-time Analysis**: Instant sentiment prediction with confidence scores
- **Image Upload**: Attach product images to reviews (supports PNG, JPG, GIF, WEBP)
- **Analysis History**: Track last 10 analyses with timestamps
- **Statistics Dashboard**: Visual overview of positive/negative/neutral counts
- **Character Counter**: Real-time text length tracking
- **Mobile Responsive**: Works seamlessly on all devices

## Project Structure

```
Sentiment-Analysis-Project/
│
├── app.py                       # Flask web application
├── templates/
│   └── index.html              # Web interface template
├── static/
│   ├── main.css                # Custom styling
│   ├── uploads/                # User-uploaded images
│   └── model/
│       ├── model.pickle        # Trained Logistic Regression model
│       ├── vocabulary.txt      # Model vocabulary (filtered)
│       └── corpora/            # Stopwords for multiple languages
│
├── artifacts/
│   ├── kaggle.json             # Kaggle API credentials
│   └── sentiment_analysis.csv  # Training dataset
│
├── notebooks/
│   ├── 01.download_dataset.ipynb   # Data acquisition notebook
│   └── 02.model_building.ipynb     # Model training notebook
│
├── env/                        # Virtual environment
├── requirements.txt            # Python dependencies
├── README.md                   # Project documentation
└── .gitignore                  # Git ignore file
```

## Installation

### Prerequisites

- Python 3.8+
- pip package manager
- Git

### Setup Instructions

1. **Clone the repository**
   ```bash
   git clone https://github.com/hashi-kavi/Sentiment-Analysis-Project.git
   cd Sentiment-Analysis-Project
   ```

2. **Create and activate virtual environment**
   
   On Windows:
   ```bash
   python -m venv env
   env\Scripts\activate
   ```
   
   On macOS/Linux:
   ```bash
   python -m venv env
   source env/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install flask nltk scikit-learn pandas numpy
   ```
   
   Or use requirements.txt (if available):
   ```bash
   pip install -r requirements.txt
   ```

## Usage

### Running the Web Application

1. **Activate virtual environment** (if not already active)
   ```bash
   env\Scripts\activate  # Windows
   source env/bin/activate  # macOS/Linux
   ```

2. **Start the Flask server**
   ```bash
   python app.py
   ```

3. **Open your browser** and navigate to:
   ```
   http://127.0.0.1:5000
   ```

4. **Analyze sentiment**:
   - (Optional) Upload a product image
   - Enter your review or text
   - Click "Analyze Sentiment"
   - View results with confidence scores

### Running the Jupyter Notebooks

1. **Download Dataset**
   ```bash
   jupyter notebook notebooks/01.download_dataset.ipynb
   ```
   This notebook downloads and prepares the sentiment analysis dataset from Kaggle.

2. **Train the Model**
   ```bash
   jupyter notebook notebooks/02.model_building.ipynb
   ```
   This notebook performs:
   - Data preprocessing (cleaning, stopword removal, stemming)
   - Vocabulary building (words appearing >10 times)
   - Model training (Logistic Regression)
   - Model evaluation and saving

### Using the Model Programmatically

```python
import pickle
import numpy as np
from nltk.stem.porter import PorterStemmer
import re
import string

# Load model and vocabulary
with open('static/model/model.pickle', 'rb') as f:
    model = pickle.load(f)

with open('static/model/vocabulary.txt', 'r') as f:
    vocabulary = [line.strip() for line in f.readlines()]

# Load stopwords
with open('static/model/corpora/stopwords/english', 'r') as f:
    stopwords = set([line.strip() for line in f.readlines()])

ps = PorterStemmer()

# Preprocessing function
def preprocess_text(text):
    text = " ".join(x.lower() for x in text.split())
    text = " ".join(re.sub(r'^https?:\/\/.*[\r\n]*','',x,flags=re.MULTILINE) for x in text.split())
    for punctuation in string.punctuation:
        text = text.replace(punctuation, '')
    text = re.sub(r'\d+', '', text)
    text = " ".join(x for x in text.split() if x not in stopwords)
    text = " ".join(ps.stem(x) for x in text.split())
    return text

# Vectorization function
def vectorizer(text, vocabulary):
    sentence_lst = np.zeros(len(vocabulary))
    for i in range(len(vocabulary)):
        if vocabulary[i] in text.split():
            sentence_lst[i] = 1
    return sentence_lst.reshape(1, -1)

# Make prediction
text = "This product exceeded my expectations!"
processed_text = preprocess_text(text)
vectorized_text = vectorizer(processed_text, vocabulary)
prediction = model.predict(vectorized_text)[0]
confidence = max(model.predict_proba(vectorized_text)[0]) * 100

sentiment = "Positive" if prediction == 1 else "Negative"
print(f"Sentiment: {sentiment} ({confidence:.2f}% confidence)")
```

## Model Details

### Algorithm
- **Model Type**: Logistic Regression (scikit-learn)
- **Input Features**: Bag-of-words representation (binary encoding)
- **Output**: Binary classification (0 = Negative, 1 = Positive)

### Training Pipeline
1. **Text Preprocessing**:
   - Convert to lowercase
   - Remove URLs using regex
   - Remove punctuation
   - Remove numbers
   - Filter stopwords (English)
   - Apply Porter Stemming

2. **Vocabulary Building**:
   - Extract unique tokens from training data
   - Filter words appearing ≤10 times
   - Create binary bag-of-words vectors

3. **Model Training**:
   - Algorithm: Logistic Regression
   - Training Data: Kaggle sentiment analysis dataset
   - Validation: Train-test split

### Performance Considerations
The model provides reasonable accuracy for straightforward sentiment but has known limitations (see below).

## Known Limitations

Through testing, several limitations of the bag-of-words approach have been identified:

### 1. **Negation Handling**
- "not bad" → Often predicted as Negative (should be Positive)
- "not my type" → May predict as Positive (should be Negative)
- **Cause**: Bag-of-words treats each word independently; doesn't understand "not" flips sentiment

### 2. **Vocabulary Filtering**
- "This is very good" → May predict as Negative
- "I hate this" → May predict as Positive
- **Cause**: Words appearing ≤10 times in training data are excluded, potentially removing key sentiment indicators like "good", "bad", "hate"

### 3. **Context Insensitivity**
- News headlines with negative words (e.g., "shooting aftermath") → Predicted as Negative even if just reporting
- **Cause**: Model doesn't understand context or distinguish between descriptive vs. emotional language

### 4. **Sarcasm Detection**
- Sarcastic comments are not detected
- **Cause**: Requires understanding tone and context beyond word presence

### Recommendations for Improvement
- Use **n-grams** (bigrams/trigrams) to capture phrases like "not good"
- Lower vocabulary threshold to include more words
- Implement **TF-IDF** instead of binary bag-of-words
- Use **transformer models** (BERT, RoBERTa) for better context understanding
- Add negation handling preprocessing (flip sentiment of words after "not", "no", "never")

## Dependencies

### Core Libraries
- **Flask** (3.1+) - Web framework
- **NLTK** - Natural Language Toolkit for stemming and stopwords
- **scikit-learn** - Machine learning (Logistic Regression)
- **NumPy** - Numerical operations and array handling
- **Pandas** - Data manipulation (for training notebooks)
- **Werkzeug** - File upload handling

### Frontend
- **Bootstrap 5.3** - Responsive UI framework
- **Font Awesome 6.4** - Icons
- **Google Fonts (Inter)** - Typography

### Development Tools
- **Jupyter Notebook** - Interactive development and training
- **Matplotlib/Seaborn** - Data visualization (optional)

## Web Interface Features

- **Hero Section**: Eye-catching gradient design with animated floating icon
- **Sentiment Analyzer Card**: 
  - Image upload with preview
  - Character counter
  - Real-time validation
  - Loading animations
- **Results Display**:
  - Sentiment badge with color coding (Green=Positive, Red=Negative)
  - Confidence percentage with progress bar
  - Product image display
  - Animated transitions
- **Statistics Dashboard**: Real-time analytics of all analyses
- **History Timeline**: Last 10 analyses with timestamps and confidence scores
- **Responsive Design**: Mobile-first approach, works on all screen sizes

## Testing Examples

### Should Work Well
```
"amazing product" → Positive
"terrible experience" → Negative  
"fantastic quality" → Positive
```

### May Struggle
```
"not bad" → Expected: Positive, May predict: Negative
"this is very good" → Expected: Positive, May predict: Negative
"I hate this" → Expected: Negative, May predict: Positive
"worst experience ever" → Expected: Negative, May predict: Positive
```

## Contributing

Contributions are welcome! Areas for improvement:

1. **Model Enhancements**:
   - Implement n-gram features
   - Add negation handling
   - Try different ML algorithms (SVM, Random Forest)
   - Integrate pre-trained embeddings (Word2Vec, GloVe)

2. **Web Interface**:
   - Add batch analysis (multiple texts at once)
   - Export results to CSV/PDF
   - Add more visualizations (sentiment over time)
   - Multi-language support

3. **Documentation**:
   - Add API documentation
   - Create tutorial videos
   - Add more testing examples

**How to contribute:**
1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## License

This project is open source and available under the [MIT License](LICENSE).

## Author

**hashi-kavi**
- GitHub: [@hashi-kavi](https://github.com/hashi-kavi)

## Acknowledgments

- **Original Methodology**: This project follows the training approach from [dineshpiyasamara's sentiment_analysis_project](https://github.com/dineshpiyasamara/sentiment_analysis_project)
- **Dataset**: Kaggle sentiment analysis dataset
- **Libraries**: NLTK, scikit-learn, Flask, Bootstrap
- **Community**: Open-source contributors and educational resources

## Project Learnings

This project demonstrates:
- End-to-end ML pipeline (data collection → preprocessing → training → deployment)
- Web application development with Flask
- Understanding of NLP preprocessing techniques
- Model limitation analysis and documentation
- UI/UX design with Bootstrap 5
- File upload handling and image management

---

**If you find this project helpful, please consider giving it a star on GitHub!**

## Quick Links

- [Live Demo](http://127.0.0.1:5000) (run locally)
- [Model Training Notebook](notebooks/02.model_building.ipynb)
- [Issues & Bug Reports](https://github.com/hashi-kavi/Sentiment-Analysis-Project/issues)
- [Original Reference](https://github.com/dineshpiyasamara/sentiment_analysis_project)
