# Sentiment Analysis Project

A machine learning project for analyzing sentiment in text data using Natural Language Processing (NLP) techniques.

## Overview

This project implements a sentiment analysis model that classifies text into different sentiment categories (positive, negative, neutral). The model is trained on sentiment analysis datasets and uses various NLP preprocessing techniques to achieve accurate predictions.

## Features

- **Text Preprocessing**: Includes tokenization, stopword removal, and text normalization
- **Machine Learning Model**: Trained sentiment classifier with optimized hyperparameters
- **Multi-language Stopwords**: Support for stopwords in 37+ languages
- **Jupyter Notebooks**: Interactive notebooks for data exploration and model training
- **Pre-trained Model**: Ready-to-use model saved in pickle format

## Project Structure

```
Sentiment-Analysis-Project/
│
├── artifacts/
│   ├── kaggle.json              # Kaggle API credentials
│   └── sentiment_analysis.csv   # Dataset
│
├── notebooks/
│   ├── 01.download_dataset.ipynb   # Data acquisition notebook
│   └── 02.model_building.ipynb     # Model training notebook
│
├── static/
│   └── model/
│       ├── model.pickle         # Trained model
│       ├── vocabulary.txt       # Model vocabulary
│       └── corpora/             # Stopwords for multiple languages
│
├── env/                         # Virtual environment
├── README.md                    # Project documentation
└── .gitignore                   # Git ignore file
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
   pip install -r requirements.txt
   ```

## Usage

### Running the Notebooks

1. **Download Dataset**
   ```bash
   jupyter notebook notebooks/01.download_dataset.ipynb
   ```
   This notebook downloads and prepares the sentiment analysis dataset.

2. **Train the Model**
   ```bash
   jupyter notebook notebooks/02.model_building.ipynb
   ```
   This notebook performs data preprocessing, model training, and evaluation.

### Using the Pre-trained Model

```python
import pickle

# Load the trained model
with open('static/model/model.pickle', 'rb') as f:
    model = pickle.load(f)

# Make predictions
text = "This is a great product!"
prediction = model.predict([text])
print(f"Sentiment: {prediction}")
```

## Model Details

- **Algorithm**: [Specify your algorithm - e.g., Logistic Regression, Naive Bayes, etc.]
- **Training Data**: Sentiment analysis dataset from Kaggle
- **Preprocessing**: Tokenization, stopword removal, lemmatization
- **Performance Metrics**: [Add your model's accuracy, precision, recall, F1-score]

## Dependencies

Key libraries used in this project:
- `pandas` - Data manipulation
- `numpy` - Numerical operations
- `scikit-learn` - Machine learning algorithms
- `nltk` - Natural Language Processing
- `jupyter` - Interactive notebooks
- `matplotlib/seaborn` - Data visualization

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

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

- **Original Project**: This project was built following the approach from [dineshpiyasamara's sentiment_analysis_project](https://github.com/dineshpiyasamara/sentiment_analysis_project)
- Dataset source: Kaggle
- NLTK for providing comprehensive NLP tools
- Open-source community for various libraries and tools

---

If you find this project helpful, please consider giving it a star on GitHub!
