from flask import Flask, render_template, request, jsonify
import pickle
import re
import string
from datetime import datetime
import numpy as np
from nltk.stem.porter import PorterStemmer
from werkzeug.utils import secure_filename
import os
from logger import logging

app = Flask(__name__)

# Configure file uploads
UPLOAD_FOLDER = 'static/uploads'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif', 'webp'}
MAX_FILE_SIZE = 5 * 1024 * 1024  # 5MB

if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = MAX_FILE_SIZE

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

# Initialize Porter Stemmer
ps = PorterStemmer()

# Load the trained model and vocabulary
try:
    with open('static/model/model.pickle', 'rb') as f:
        model = pickle.load(f)
    
    # Load vocabulary
    with open('static/model/vocabulary.txt', 'r') as f:
        vocabulary = [line.strip() for line in f.readlines()]
    
    # Load stopwords
    with open('static/model/corpora/stopwords/english', 'r') as f:
        stopwords = set([line.strip() for line in f.readlines()])
    
    model_loaded = True
    logging.info(f"Model loaded successfully with {len(vocabulary)} vocabulary words")
except Exception as e:
    model_loaded = False
    vocabulary = []
    stopwords = set()
    logging.error(f"Model not loaded - {e}")

# Store analysis history
analysis_history = []

def preprocess_text(text):
    """Complete text preprocessing pipeline matching the training process"""
    # Convert to lowercase
    text = " ".join(x.lower() for x in text.split())
    
    # Remove links
    text = " ".join(re.sub(r'^https?:\/\/.*[\r\n]*','',x,flags=re.MULTILINE) for x in text.split())
    
    # Remove punctuation
    for punctuation in string.punctuation:
        text = text.replace(punctuation, '')
    
    # Remove numbers
    text = re.sub(r'\d+', '', text)
    
    # Remove stopwords
    text = " ".join(x for x in text.split() if x not in stopwords)
    
    # Apply stemming
    text = " ".join(ps.stem(x) for x in text.split())
    
    return text

def vectorizer(text, vocabulary):
    """Convert text to vector using vocabulary (bag of words)"""
    sentence_lst = np.zeros(len(vocabulary))
    
    for i in range(len(vocabulary)):
        if vocabulary[i] in text.split():
            sentence_lst[i] = 1
            
    return sentence_lst.reshape(1, -1)  # Reshape to 2D array for model

@app.route("/")
def index():
    stats = {
        'total_analyses': len(analysis_history),
        'positive': sum(1 for item in analysis_history if item['sentiment'] == 'Positive'),
        'negative': sum(1 for item in analysis_history if item['sentiment'] == 'Negative'),
        'neutral': sum(1 for item in analysis_history if item['sentiment'] == 'Neutral')
    }
    return render_template("index.html", 
                         model_loaded=model_loaded, 
                         stats=stats,
                         history=analysis_history[-10:][::-1])  # Last 10 in reverse

@app.route("/analyze", methods=["POST"])
def analyze():
    if not model_loaded:
        return jsonify({
            'error': 'Model not loaded',
            'sentiment': 'Error',
            'confidence': 0
        })
    
    data = request.get_json()
    text = data.get('text', '')
    
    if not text.strip():
        return jsonify({
            'error': 'Please enter some text',
            'sentiment': 'Error',
            'confidence': 0
        })
    
    try:
        # Preprocess the text
        processed_text = preprocess_text(text)
        logging.info(f"Text : {text}")
        logging.info(f"Preprocessed Text : {processed_text}")
        
        # Vectorize the text
        vectorized_text = vectorizer(processed_text, vocabulary)
        logging.info(f"Vectorized Text : {vectorized_text}")
        
        # Make prediction
        prediction = model.predict(vectorized_text)[0]
        
        # Get probability/confidence if available
        try:
            probabilities = model.predict_proba(vectorized_text)[0]
            confidence = max(probabilities) * 100
        except:
            confidence = 85  # Default confidence if not available
        
        # Map prediction to sentiment (0=positive, 1=negative)
        sentiment_map = {0: 'Positive', 1: 'Negative'}
        sentiment = sentiment_map.get(prediction, 'Neutral')
        
        logging.info(f"Prediction : {sentiment.lower()}")
        
        # Add to history
        analysis_history.append({
            'text': text[:100] + ('...' if len(text) > 100 else ''),
            'sentiment': sentiment,
            'confidence': round(confidence, 2),
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'image_url': None
        })
        
        return jsonify({
            'sentiment': sentiment,
            'confidence': round(confidence, 2),
            'text': text
        })
    except Exception as e:
        logging.error(f"Error during prediction: {e}")
        return jsonify({
            'error': f'Prediction error: {str(e)}',
            'sentiment': 'Error',
            'confidence': 0
        })

@app.route("/clear_history", methods=["POST"])
def clear_history():
    analysis_history.clear()
    return jsonify({'success': True})

@app.route("/upload_image", methods=["POST"])
def upload_image():
    """Handle image upload"""
    if 'image' not in request.files:
        return jsonify({'error': 'No image provided'}), 400
    
    file = request.files['image']
    
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    
    if not allowed_file(file.filename):
        return jsonify({'error': 'Invalid file type. Allowed: PNG, JPG, JPEG, GIF, WEBP'}), 400
    
    try:
        filename = secure_filename(file.filename)
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S_')
        filename = timestamp + filename
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        image_url = f'/static/uploads/{filename}'
        return jsonify({
            'success': True,
            'image_url': image_url,
            'filename': filename
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == "__main__":
    app.run(debug=True)