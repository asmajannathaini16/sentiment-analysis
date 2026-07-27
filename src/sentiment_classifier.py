import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.metrics import confusion_matrix, classification_report
from textblob import TextBlob
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
import pickle
import os

class SentimentClassifier:
    def __init__(self):
        self.vectorizer = TfidfVectorizer(max_features=5000, stop_words='english')
        self.models = {}
        self.results = {}
        self.analyzer = SentimentIntensityAnalyzer()
    
    def prepare_data(self, df, text_column='text', label_column='sentiment'):
        """Prepare data for training"""
        X = df[text_column]
        y = df[label_column]
        
        # Vectorize text
        X_vectorized = self.vectorizer.fit_transform(X)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X_vectorized, y, test_size=0.2, random_state=42
        )
        
        return X_train, X_test, y_train, y_test
    
    def train_naive_bayes(self, X_train, y_train):
        """Train Naive Bayes classifier"""
        model = MultinomialNB()
        model.fit(X_train, y_train)
        self.models['Naive Bayes'] = model
        return model
    
    def train_logistic_regression(self, X_train, y_train):
        """Train Logistic Regression classifier"""
        model = LogisticRegression(max_iter=1000, random_state=42)
        model.fit(X_train, y_train)
        self.models['Logistic Regression'] = model
        return model
    
    def train_svm(self, X_train, y_train):
        """Train SVM classifier"""
        model = SVC(kernel='linear', random_state=42)
        model.fit(X_train, y_train)
        self.models['SVM'] = model
        return model
    
    def evaluate_model(self, model, X_test, y_test, model_name):
        """Evaluate model performance"""
        y_pred = model.predict(X_test)
        
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, average='weighted', zero_division=0)
        recall = recall_score(y_test, y_pred, average='weighted', zero_division=0)
        f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
        
        self.results[model_name] = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'predictions': y_pred,
            'true_labels': y_test
        }
        
        return accuracy, precision, recall, f1
    
    def textblob_sentiment(self, text):
        """Get sentiment using TextBlob"""
        blob = TextBlob(text)
        polarity = blob.sentiment.polarity
        
        if polarity > 0.1:
            return 'positive'
        elif polarity < -0.1:
            return 'negative'
        else:
            return 'neutral'
    
    def vader_sentiment(self, text):
        """Get sentiment using VADER"""
        scores = self.analyzer.polarity_scores(text)
        compound = scores['compound']
        
        if compound >= 0.05:
            return 'positive'
        elif compound <= -0.05:
            return 'negative'
        else:
            return 'neutral'
    
    def predict(self, text, model_name='Logistic Regression'):
        """Predict sentiment for new text"""
        text_vectorized = self.vectorizer.transform([text])
        model = self.models[model_name]
        prediction = model.predict(text_vectorized)[0]
        return prediction
    
    def save_model(self, model_name, filename):
        """Save trained model to file"""
        os.makedirs('models', exist_ok=True)
        with open(f'models/{filename}', 'wb') as f:
            pickle.dump(self.models[model_name], f)
    
    def load_model(self, filename):
        """Load model from file"""
        with open(f'models/{filename}', 'rb') as f:
            return pickle.load(f)
    
    def print_results(self):
        """Print evaluation results"""
        print("\n" + "="*60)
        print("MODEL PERFORMANCE COMPARISON")
        print("="*60)
        
        for model_name, metrics in self.results.items():
            print(f"\n{model_name}:")
            print(f"  Accuracy:  {metrics['accuracy']:.4f}")
            print(f"  Precision: {metrics['precision']:.4f}")
            print(f"  Recall:    {metrics['recall']:.4f}")
            print(f"  F1-Score:  {metrics['f1']:.4f}")

if __name__ == "__main__":
    # Example usage
    classifier = SentimentClassifier()
    print("Sentiment Classifier initialized successfully!")