import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
from sklearn.metrics import confusion_matrix
import pandas as pd
import os

class Visualizations:
    def __init__(self, style='seaborn-v0_8-darkgrid'):
        plt.style.use(style)
        sns.set_palette("husl")
        os.makedirs('results', exist_ok=True)
    
    def plot_sentiment_distribution(self, df, sentiment_column='sentiment', title='Sentiment Distribution'):
        """Plot sentiment distribution"""
        plt.figure(figsize=(10, 6))
        sentiment_counts = df[sentiment_column].value_counts()
        colors = ['#2ecc71', '#e74c3c', '#95a5a6']
        
        sentiment_counts.plot(kind='bar', color=colors, edgecolor='black', linewidth=1.5)
        plt.title(title, fontsize=16, fontweight='bold')
        plt.xlabel('Sentiment', fontsize=12)
        plt.ylabel('Count', fontsize=12)
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig('results/sentiment_distribution.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("✓ Sentiment distribution plot saved")
    
    def plot_wordcloud(self, texts, sentiment_label, title):
        """Generate WordCloud for texts"""
        combined_text = ' '.join(texts)
        wordcloud = WordCloud(width=800, height=400, background_color='white',
                             colormap='viridis', max_words=100).generate(combined_text)
        
        plt.figure(figsize=(12, 6))
        plt.imshow(wordcloud, interpolation='bilinear')
        plt.title(title, fontsize=16, fontweight='bold')
        plt.axis('off')
        plt.tight_layout()
        plt.savefig(f'results/wordcloud_{sentiment_label}.png', dpi=300, bbox_inches='tight')
        plt.close()
        print(f"✓ WordCloud for {sentiment_label} sentiment saved")
    
    def plot_confusion_matrix(self, y_true, y_pred, model_name):
        """Plot confusion matrix"""
        cm = confusion_matrix(y_true, y_pred)
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=True,
                   xticklabels=['Negative', 'Neutral', 'Positive'],
                   yticklabels=['Negative', 'Neutral', 'Positive'])
        plt.title(f'Confusion Matrix - {model_name}', fontsize=14, fontweight='bold')
        plt.ylabel('True Label', fontsize=12)
        plt.xlabel('Predicted Label', fontsize=12)
        plt.tight_layout()
        plt.savefig(f'results/confusion_matrix_{model_name.replace(" ", "_")}.png', dpi=300, bbox_inches='tight')
        plt.close()
        print(f"✓ Confusion matrix for {model_name} saved")
    
    def plot_model_comparison(self, results):
        """Compare multiple models"""
        metrics_df = pd.DataFrame(results).T
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle('Model Performance Comparison', fontsize=16, fontweight='bold')
        
        metrics = ['accuracy', 'precision', 'recall', 'f1']
        axes = axes.flatten()
        
        for idx, metric in enumerate(metrics):
            metrics_df[metric].plot(kind='barh', ax=axes[idx], color='skyblue', edgecolor='black')
            axes[idx].set_title(f'{metric.capitalize()}', fontsize=12, fontweight='bold')
            axes[idx].set_xlabel('Score', fontsize=10)
            axes[idx].set_xlim(0, 1)
        
        plt.tight_layout()
        plt.savefig('results/model_comparison.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("✓ Model comparison plot saved")
    
    def plot_sentiment_timeline(self, df, date_column, sentiment_column):
        """Plot sentiment over time"""
        if date_column not in df.columns:
            print(f"Warning: {date_column} column not found")
            return
        
        df_sorted = df.sort_values(date_column)
        sentiment_over_time = df_sorted.groupby([pd.Grouper(key=date_column, freq='D'), sentiment_column]).size().unstack(fill_value=0)
        
        plt.figure(figsize=(14, 6))
        sentiment_over_time.plot(ax=plt.gca(), linewidth=2, marker='o')
        plt.title('Sentiment Trends Over Time', fontsize=14, fontweight='bold')
        plt.xlabel('Date', fontsize=12)
        plt.ylabel('Count', fontsize=12)
        plt.legend(title='Sentiment')
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig('results/sentiment_timeline.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("✓ Sentiment timeline plot saved")
    
    def plot_text_length_distribution(self, df, text_column='text'):
        """Plot distribution of text lengths"""
        text_lengths = df[text_column].str.len()
        
        plt.figure(figsize=(10, 6))
        plt.hist(text_lengths, bins=30, color='steelblue', edgecolor='black', alpha=0.7)
        plt.title('Distribution of Text Lengths', fontsize=14, fontweight='bold')
        plt.xlabel('Text Length (characters)', fontsize=12)
        plt.ylabel('Frequency', fontsize=12)
        plt.tight_layout()
        plt.savefig('results/text_length_distribution.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("✓ Text length distribution plot saved")

if __name__ == "__main__":
    viz = Visualizations()
    print("Visualizations module initialized successfully!")