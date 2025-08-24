from flask import Flask, render_template, request, jsonify
import pandas as pd
import numpy as np
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score
import joblib
import warnings
warnings.filterwarnings('ignore')

app = Flask(__name__)

# Download required NLTK data
try:
    nltk.download('punkt', quiet=True)
    nltk.download('stopwords', quiet=True)
    nltk.download('wordnet', quiet=True)
    print("NLTK downloads completed")
except:
    print("NLTK downloads may have issues")

class SentimentAnalyzer:
    def __init__(self):
        self.lemmatizer = WordNetLemmatizer()
        self.stop_words = set(stopwords.words('english'))
        self.vectorizer = TfidfVectorizer(max_features=5000, stop_words='english')
        self.model = None
        self.is_trained = False
    
    def preprocess_text(self, text):
        """Text preprocessing for sentiment analysis"""
        if isinstance(text, str):
            # Convert to lowercase
            text = text.lower()
            
            # Remove HTML tags, special characters, and digits
            text = re.sub(r'<.*?>', '', text)
            text = re.sub(r'[^a-zA-Z\s]', '', text)
            
            # Simple tokenization
            tokens = text.split()
            
            # Remove stopwords and lemmatize
            tokens = [self.lemmatizer.lemmatize(word) for word in tokens 
                     if word not in self.stop_words and len(word) > 2]
            
            return ' '.join(tokens)
        return ''
    
    def load_imdb_data(self):
        """Load the actual IMDb dataset"""
        try:
            print("Loading IMDb dataset...")
            data = pd.read_csv('imdb_dataset.csv')
            
            # Check if the dataset has the expected structure
            if 'review' not in data.columns or 'sentiment' not in data.columns:
                raise ValueError("Dataset doesn't have expected columns 'review' and 'sentiment'")
            
            # Map sentiment to numerical values
            data['sentiment'] = data['sentiment'].map({'positive': 1, 'negative': 0})
            
            print(f"Dataset loaded: {len(data)} reviews")
            print(f"Positive reviews: {len(data[data['sentiment'] == 1])}")
            print(f"Negative reviews: {len(data[data['sentiment'] == 0])}")
            
            return data
            
        except Exception as e:
            print(f"Error loading IMDb dataset: {e}")
            return None
    
    def train_model(self):
        """Train the model using actual IMDb data"""
        try:
            # Load the real dataset
            data = self.load_imdb_data()
            if data is None:
                return False
            
            # Use a smaller sample for faster training (5000 reviews)
            data = data.sample(n=5000, random_state=42, replace=False)
            
            print("Preprocessing text...")
            data['cleaned_review'] = data['review'].apply(self.preprocess_text)
            
            # Remove empty reviews after preprocessing
            data = data[data['cleaned_review'].str.len() > 0]
            
            X = data['cleaned_review']
            y = data['sentiment']
            
            # Split data
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42, stratify=y
            )
            
            # Vectorize text
            print("Vectorizing text...")
            X_train_vec = self.vectorizer.fit_transform(X_train)
            X_test_vec = self.vectorizer.transform(X_test)
            
            # Train model
            print("Training Logistic Regression model...")
            self.model = LogisticRegression(random_state=42, max_iter=1000)
            self.model.fit(X_train_vec, y_train)
            
            # Evaluate
            y_pred = self.model.predict(X_test_vec)
            accuracy = accuracy_score(y_test, y_pred)
            f1 = f1_score(y_test, y_pred)
            
            print(f"Model trained successfully!")
            print(f"Accuracy: {accuracy:.4f}")
            print(f"F1-Score: {f1:.4f}")
            
            self.is_trained = True
            
            # Save model
            model_data = {
                'model': self.model,
                'vectorizer': self.vectorizer,
                'accuracy': accuracy,
                'f1_score': f1
            }
            
            joblib.dump(model_data, 'sentiment_model.pkl')
            return True
            
        except Exception as e:
            print(f"Training error: {e}")
            return False
    
    def load_model(self):
        """Load trained model"""
        try:
            print("Loading existing model...")
            model_data = joblib.load('sentiment_model.pkl')
            self.model = model_data['model']
            self.vectorizer = model_data['vectorizer']
            self.is_trained = True
            print("Model loaded successfully!")
            print(f"Model accuracy: {model_data['accuracy']:.4f}")
            return True
        except Exception as e:
            print(f"Model loading failed: {e}")
            return False
    
    def predict_sentiment(self, text):
        """Predict sentiment of text"""
        if not self.is_trained:
            if not self.load_model():
                if not self.train_model():
                    return {"error": "Model not trained and could not be trained"}
        
        cleaned_text = self.preprocess_text(text)
        if len(cleaned_text.split()) < 3:
            return {"error": "Text is too short. Please enter a longer review."}
        
        try:
            text_vectorized = self.vectorizer.transform([cleaned_text])
            prediction = self.model.predict(text_vectorized)[0]
            probability = self.model.predict_proba(text_vectorized)[0]
            
            return {
                'sentiment': 'POSITIVE' if prediction == 1 else 'NEGATIVE',
                'confidence': float(max(probability)),
                'positive_probability': float(probability[1]),
                'negative_probability': float(probability[0])
            }
        except Exception as e:
            return {"error": f"Prediction error: {str(e)}"}

# Initialize analyzer
analyzer = SentimentAnalyzer()

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()
        if not data or 'text' not in data:
            return jsonify({'error': 'No text provided'})
        
        text = data['text'].strip()
        if not text:
            return jsonify({'error': 'Empty text'})
        
        result = analyzer.predict_sentiment(text)
        return jsonify(result)
        
    except Exception as e:
        return jsonify({'error': f'Server error: {str(e)}'})

@app.route('/train', methods=['POST'])
def train():
    try:
        success = analyzer.train_model()
        if success:
            return jsonify({'message': 'Model trained successfully with IMDb dataset!'})
        else:
            return jsonify({'error': 'Training failed. Check console for details.'})
    except Exception as e:
        return jsonify({'error': str(e)})

@app.route('/model_info')
def model_info():
    if analyzer.is_trained:
        return jsonify({
            'status': 'trained',
            'model_type': 'Logistic Regression',
            'dataset': 'IMDb Movie Reviews'
        })
    else:
        return jsonify({'status': 'not trained'})

if __name__ == '__main__':
    # Try to load existing model first, else train new one
    if not analyzer.load_model():
        print("Training new model with IMDb dataset...")
        analyzer.train_model()
    app.run(debug=True, host='0.0.0.0', port=5000)