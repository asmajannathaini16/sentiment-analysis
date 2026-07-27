import pandas as pd
import numpy as np
from data_preprocessing import DataPreprocessor
from sentiment_classifier import SentimentClassifier
from visualizations import Visualizations
import os

def load_sample_data():
    """Load or create sample sentiment data"""
    # Sample tweets/reviews for demonstration
    data = {
        'text': [
            'This product is absolutely amazing! I love it so much.',
            'Terrible experience. Very disappointed with the quality.',
            'It is okay, nothing special but gets the job done.',
            'Excellent service and great customer support!',
            'Worst purchase ever. Complete waste of money.',
            'Pretty good, would recommend to friends.',
            'I am very happy with this product!',
            'Poor quality and overpriced. Not worth it.',
            'Average product, met my expectations.',
            'Outstanding quality! Highly recommended!'
        ],
        'sentiment': [
            'positive', 'negative', 'neutral',
            'positive', 'negative', 'positive',
            'positive', 'negative', 'neutral',
            'positive'
        ]
    }
    return pd.DataFrame(data)

def main():
    print("\n" + "="*70)
    print("SENTIMENT ANALYSIS ON SOCIAL MEDIA - AI & DATA SCIENCE PROJECT")
    print("="*70)
    
    # Step 1: Load Data
    print("\n[Step 1] Loading data...")
    try:
        if os.path.exists('data/sentiment_data.csv'):
            df = pd.read_csv('data/sentiment_data.csv')
            print(f"✓ Loaded {len(df)} records from sentiment_data.csv")
        else:
            df = load_sample_data()
            os.makedirs('data', exist_ok=True)
            df.to_csv('data/sentiment_data.csv', index=False)
            print(f"✓ Created sample dataset with {len(df)} records")
    except Exception as e:
        print(f"✗ Error loading data: {e}")
        return
    
    print(f"\nDataset Info:")
    print(df.head())
    print(f"\nSentiment Distribution:")
    print(df['sentiment'].value_counts())
    
    # Step 2: Data Preprocessing
    print("\n[Step 2] Preprocessing data...")
    preprocessor = DataPreprocessor()
    df = preprocessor.preprocess_dataset(df, text_column='text')
    print("✓ Data preprocessing completed")
    print(f"Sample cleaned text: {df['cleaned_text'].iloc[0]}")
    
    # Step 3: Train Models
    print("\n[Step 3] Training sentiment classification models...")
    classifier = SentimentClassifier()
    
    X_train, X_test, y_train, y_test = classifier.prepare_data(df)
    print(f"✓ Data split: {len(X_train)} training, {len(X_test)} testing")
    
    print("\n  Training models...")
    classifier.train_naive_bayes(X_train, y_train)
    print("  ✓ Naive Bayes trained")
    
    classifier.train_logistic_regression(X_train, y_train)
    print("  ✓ Logistic Regression trained")
    
    classifier.train_svm(X_train, y_train)
    print("  ✓ SVM trained")
    
    # Step 4: Evaluate Models
    print("\n[Step 4] Evaluating models...")
    for model_name, model in classifier.models.items():
        acc, prec, rec, f1 = classifier.evaluate_model(model, X_test, y_test, model_name)
        print(f"✓ {model_name}: Accuracy={acc:.4f}, F1={f1:.4f}")
    
    classifier.print_results()
    
    # Step 5: Generate Visualizations
    print("\n[Step 5] Generating visualizations...")
    viz = Visualizations()
    
    viz.plot_sentiment_distribution(df, sentiment_column='sentiment')
    
    # Wordclouds for each sentiment
    for sentiment in df['sentiment'].unique():
        texts = df[df['sentiment'] == sentiment]['text'].values
        if len(texts) > 0:
            viz.plot_wordcloud(texts, sentiment, f'WordCloud - {sentiment.capitalize()} Sentiments')
    
    # Confusion matrices
    for model_name, results in classifier.results.items():
        viz.plot_confusion_matrix(
            results['true_labels'],
            results['predictions'],
            model_name
        )
    
    # Model comparison
    results_dict = {k: v for k, v in classifier.results.items()}
    viz.plot_model_comparison(results_dict)
    
    # Text length distribution
    viz.plot_text_length_distribution(df, text_column='text')
    
    # Step 6: Test with New Data
    print("\n[Step 6] Testing with sample inputs...")
    test_samples = [
        "This is fantastic! I absolutely love it!",
        "Terrible experience, very disappointed.",
        "It's okay, nothing special."
    ]
    
    print("\nSentiment Predictions:")
    print("-" * 60)
    for text in test_samples:
        cleaned = preprocessor.preprocess_text(text)
        pred = classifier.predict(cleaned, 'Logistic Regression')
        textblob_pred = classifier.textblob_sentiment(text)
        vader_pred = classifier.vader_sentiment(text)
        print(f"Text: {text}")
        print(f"  ML Model: {pred} | TextBlob: {textblob_pred} | VADER: {vader_pred}")
        print()
    
    # Step 7: Save Results
    print("[Step 7] Saving results...")
    os.makedirs('results', exist_ok=True)
    
    # Save results report
    with open('results/sentiment_report.txt', 'w') as f:
        f.write("SENTIMENT ANALYSIS PROJECT - RESULTS REPORT\n")
        f.write("="*60 + "\n\n")
        f.write(f"Dataset Size: {len(df)} records\n")
        f.write(f"Sentiment Distribution:\n")
        for sentiment, count in df['sentiment'].value_counts().items():
            f.write(f"  {sentiment}: {count} ({count/len(df)*100:.1f}%)\n")
        f.write("\nMODEL PERFORMANCE:\n")
        f.write("-"*60 + "\n")
        for model_name, metrics in classifier.results.items():
            f.write(f"\n{model_name}:\n")
            f.write(f"  Accuracy:  {metrics['accuracy']:.4f}\n")
            f.write(f"  Precision: {metrics['precision']:.4f}\n")
            f.write(f"  Recall:    {metrics['recall']:.4f}\n")
            f.write(f"  F1-Score:  {metrics['f1']:.4f}\n")
    
    print("✓ Results saved to results/sentiment_report.txt")
    
    # Save processed data
    df.to_csv('data/processed_data.csv', index=False)
    print("✓ Processed data saved to data/processed_data.csv")
    
    print("\n" + "="*70)
    print("PROJECT COMPLETED SUCCESSFULLY!")
    print("Check 'results/' folder for visualizations and 'data/' for processed data")
    print("="*70 + "\n")

if __name__ == "__main__":
    main()