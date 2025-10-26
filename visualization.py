import pandas as pd
import matplotlib.pyplot as plt
from wordcloud import WordCloud
import os

# --- Configuration for data files ---
SENTIMENT_FILE = "sentiment_results.csv"
ASPECTS_FILE = "aspects_results.csv"

def load_data_for_analysis():
    """Loads the pre-processed sentiment and aspects data from CSV files."""
    try:
        df_sentiment = pd.read_csv(SENTIMENT_FILE)
        df_aspects = pd.read_csv(ASPECTS_FILE)
        
        # Ensure 'aspect' column is lowercase for accurate grouping
        if 'aspect' in df_aspects.columns:
            df_aspects['aspect'] = df_aspects['aspect'].str.lower().str.strip()
        
        return df_sentiment, df_aspects
    except FileNotFoundError as e:
        print(f"Error: Required file not found. Please ensure {e.filename} exists.")
        print("You must successfully complete Steps 1-3 to generate these files.")
        return None, None

def visualize_sentiment_distribution(df):
    """Generates a bar chart of the overall sentiment distribution."""
    print("\n--- Generating Sentiment Distribution Chart (C-a) ---")
    
    sentiment_counts = df['sentiment'].value_counts()
    
    plt.figure(figsize=(8, 6))
    sentiment_counts.plot(kind='bar', color=['green', 'red', 'gray'])
    plt.title('Overall Customer Sentiment Distribution')
    plt.xlabel('Sentiment Category')
    plt.ylabel('Number of Reviews')
    plt.xticks(rotation=0)
    
    # Add counts to the top of the bars
    for index, value in enumerate(sentiment_counts):
        plt.text(index, value + 0.5, str(value), ha='center')
        
    plt.tight_layout()
    plt.savefig('sentiment_distribution.png')
    # Use plt.show() if you are running this interactively, otherwise comment it out
    # plt.show() 
    print("Chart saved as 'sentiment_distribution.png'")

def analyze_aspect_frequency(df_aspects):
    """
    Analyzes the most frequently mentioned aspects (Tip C-b) and generates a word cloud.
    """
    print("\n--- Analyzing Aspect Frequency (C-b) and Generating Word Cloud ---")
    
    # Count the frequency of each aspect mention
    aspect_counts = df_aspects['aspect'].value_counts().nlargest(15)
    
    print("\nTop 15 Most Frequently Mentioned Aspects:")
    print(aspect_counts)

    # Generate Word Cloud
    text = ' '.join(df_aspects['aspect'].astype(str))
    wordcloud = WordCloud(width=800, height=400, background_color='white').generate(text)
    
    plt.figure(figsize=(10, 5))
    plt.imshow(wordcloud, interpolation='bilinear')
    plt.axis('off')
    plt.title('Word Cloud of Key Product Aspects')
    plt.tight_layout()
    plt.savefig('aspect_wordcloud.png')
    # plt.show()
    print("Word Cloud saved as 'aspect_wordcloud.png'")
    
    return aspect_counts

def analyze_aspect_sentiment(df_aspects, aspect_counts):
    """
    Calculates the net sentiment for the top aspects (Tip C-c, C-d, C-e).
    """
    print("\n--- Analyzing Aspect-Specific Sentiment (C-c, C-d, C-e) ---")
    
    # Filter for only the top N most frequent aspects to keep the analysis focused
    top_aspects = aspect_counts.index
    df_top = df_aspects[df_aspects['aspect'].isin(top_aspects)]
    
    # Calculate sentiment scores: +1 for Positive, -1 for Negative, 0 for Neutral
    sentiment_map = {'Positive': 1, 'Negative': -1, 'Neutral': 0}
    df_top['score'] = df_top['aspect_sentiment'].map(sentiment_map)
    
    # Group by aspect and sum the scores to get the Net Sentiment Score
    # This reveals the overall feeling toward each feature
    net_sentiment = df_top.groupby('aspect')['score'].sum().sort_values(ascending=False)
    
    # Detailed counts for the top 5 aspects
    detailed_sentiment = df_top[df_top['aspect'].isin(net_sentiment.head(5).index.tolist() + net_sentiment.tail(5).index.tolist())].groupby('aspect')['aspect_sentiment'].value_counts().unstack(fill_value=0)
    
    print("\nNet Sentiment Score for Top Aspects (Positive means strong approval):")
    print(net_sentiment)
    
    print("\nDetailed Sentiment Counts for Most Extreme Aspects:")
    print(detailed_sentiment)
    
    # Identify positive and negative aspects for recommendations (Tips C-d & C-e)
    # Highlight strengths (Highly Positive Aspects)
    positive_aspects = net_sentiment[net_sentiment > 2].head(5)
    print(f"\nHighly Positive Aspects (Strengths, Net Score > 2): {positive_aspects.index.tolist()}")
    
    # Identify areas for improvement (Highly Negative Aspects)
    negative_aspects = net_sentiment[net_sentiment < -2].tail(5)
    print(f"Highly Negative Aspects (Improvement Areas, Net Score < -2): {negative_aspects.index.tolist()}")

    return positive_aspects, negative_aspects
    
def provide_recommendations(positive_aspects, negative_aspects):
    """
    Provides actionable recommendations based on the analysis (Tip C-f & C-g).
    """
    print("\n" + "="*50)
    print(" INSIGHTS AND RECOMMENDATIONS FOR APPLE VISION PRO (C-f, C-g) ")
    print("="*50)
    
    # Tip C-g: Highlight Strengths
    if not positive_aspects.empty:
        print("✅ **Key Strengths (Maintain and Market):**")
        for aspect in positive_aspects.index:
            print(f"- **{aspect.capitalize()}**: Customers overwhelmingly love this aspect. Use this in marketing campaigns (C-g) and ensure it remains a high priority for future versions.")
    else:
        print("✅ **Key Strengths**: No aspects achieved a strong positive net score. Need to review the top positive reviews.")

    # Tip C-f: Provide Recommendations for Improvement
    if not negative_aspects.empty:
        print("\n❌ **Key Areas for Improvement (Actionable Recommendations):**")
        for aspect in negative_aspects.index:
            print(f"- **{aspect.capitalize()}**: This is causing significant customer dissatisfaction. Recommend an immediate engineering review. Specific actions could include:")
            if 'price' in aspect:
                 print("  - Recommendation: Explore options for a tiered product offering or a less expensive base model to increase market accessibility.")
            if 'comfort' in aspect or 'weight' in aspect:
                 print("  - Recommendation: Redesign the head strap and weight distribution system to address pressure points and extended use fatigue.")
            if 'battery' in aspect:
                 print("  - Recommendation: Prioritize increasing battery life or developing a lighter, more ergonomic external battery solution.")
            else:
                 print("  - Recommendation: Conduct focused user testing to pinpoint the exact pain points and develop a targeted patch or fix.")
    else:
        print("❌ **Key Areas for Improvement**: No aspects achieved a strong negative net score. Focus on general refinement.")

# --- Main execution ---
if __name__ == "__main__":
    
    df_sentiment, df_aspects = load_data_for_analysis()
    
    if df_sentiment is None or df_aspects is None:
        exit()

    # 1. Visualize Overall Sentiment (Tip C-a)
    visualize_sentiment_distribution(df_sentiment)
    
    # 2. Analyze Aspect Frequency and Word Cloud (Tip C-b)
    aspect_counts = analyze_aspect_frequency(df_aspects)
    
    # 3. Analyze Aspect Sentiment and Identify Extremes (Tips C-c, C-d, C-e)
    positive_aspects, negative_aspects = analyze_aspect_sentiment(df_aspects, aspect_counts)

    # 4. Provide Insights and Recommendations (Tips C-f, C-g)
    provide_recommendations(positive_aspects, negative_aspects)
    
    print("\nAnalysis complete. Check your project folder for the visualizations (.png files).")