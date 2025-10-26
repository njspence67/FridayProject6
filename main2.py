import sqlite3
import pandas as pd
import os
import time
import json
from dotenv import load_dotenv
from openai import OpenAI

# ... (Keep load_api_key and load_data functions unchanged) ...

def load_api_key():
    """
    Loads the OpenAI API key from the .env file.
    """
    load_dotenv()  # This line reads the .env file
    api_key = os.getenv("OPENAI_API_KEY")
    
    if not api_key:
        print("Error: OPENAI_API_KEY not found.")
        print("Please make sure you have a .env file in the same directory")
        print("with the line: OPENAI_API_KEY='your_key_here'")
        return None
    
    print("OpenAI API key loaded successfully.")
    return api_key

def load_data(db_file, table_name):
    """
    Connects to the SQLite database and loads data from a specific table
    into a pandas DataFrame.
    """
    try:
        conn = sqlite3.connect(db_file)
        query = f"SELECT * FROM {table_name}"
        df = pd.read_sql_query(query, conn)
        conn.close()
        return df
    except Exception as e:
        print(f"An error occurred loading data from '{db_file}': {e}")
        return None

# --- NEW: Sentiment Analysis Function (Needed for the 'sentiment' column) ---
def get_sentiment(client, text):
    """
    Analyzes the sentiment of a single text review using OpenAI API.
    
    Returns: 'Positive', 'Negative', or 'Neutral'
    """
    system_prompt = """
    You are a sentiment analysis expert. Analyze the following customer review 
    for the Apple Vision Pro. Classify the sentiment as 'Positive', 'Negative', 
    or 'Neutral'. Respond with ONLY one of these three words.
    """
    
    try:
        response = client.chat.completions.create(
            model="gpt-3.5-turbo",  
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": text}
            ],
            temperature=0,      
            max_tokens=10       
        )
        
        sentiment = response.choices[0].message.content.strip().replace("'", "")
        
        if sentiment in ['Positive', 'Negative', 'Neutral']:
            return sentiment
        else:
            return 'Neutral'
            
    except Exception as e:
        return 'Error'

# --- Aspect Extraction Function (Used in previous step) ---
def extract_aspects(client, text):
    """
    Extracts specific aspects and their sentiments from a single text review 
    using the OpenAI API, formatted as a JSON object containing a list.
    """
    system_prompt = f"""
    You are an expert feature extraction AI. Your task is to analyze the customer review below 
    for the Apple Vision Pro. Identify specific product aspects (e.g., 'comfort', 'price', 
    'screen resolution', 'apps') mentioned and determine the customer's sentiment 
    towards that specific aspect.
    
    Format your output STRICTLY as a JSON object with a single key 'aspects'. The value 
    of 'aspects' must be a JSON list of objects. Each object in that list must have 
    two keys: 'aspect' (the feature) and 'aspect_sentiment' ('Positive', 'Negative', or 'Neutral').
    
    Example Output:
    {{"aspects": [
        {{"aspect": "price", "aspect_sentiment": "Negative"}},
        {{"aspect": "spatial computing", "aspect_sentiment": "Positive"}}
    ]}}
    
    If no relevant aspects are mentioned, return: {{"aspects": []}}
    """
    
    try:
        response = client.chat.completions.create(
            model="gpt-3.5-turbo-1106", 
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": text}
            ],
            temperature=0,
        )
        
        json_content = response.choices[0].message.content.strip()
        data = json.loads(json_content)
        
        return data.get('aspects', []) 
            
    except Exception as e:
        return []

# --- Main execution (The critical part for saving the data) ---
if __name__ == "__main__":
    
    api_key = load_api_key()
    if not api_key:
        exit() 

    db_name = "feedback.db"
    table_name = "reviews"      
    review_column = "review_text" 

    df = load_data(db_name, table_name)
    
    if df is None or review_column not in df.columns:
        print("Exiting script. Please fix data loading issues.")
        exit()
        
    print(f"\nSuccessfully loaded {len(df)} reviews from '{table_name}'.")

    client = OpenAI(api_key=api_key)
    total_reviews = len(df)
    
    # --- CRITICAL: Step 2: Sentiment Analysis (creates the 'sentiment' data) ---
    print("\nStarting full analysis...")
    sentiments = []
    all_extracted_aspects = []

    for index, row in df.iterrows():
        review_text = row[review_column]
        
        print(f"Processing review {index + 1}/{total_reviews}...")
        
        # 1. Get Sentiment
        sentiment = get_sentiment(client, review_text)
        sentiments.append(sentiment)
        
        # 2. Extract Aspects
        aspects_list = extract_aspects(client, review_text)
        all_extracted_aspects.extend(aspects_list)
        
        time.sleep(0.5) 
        
    print("\n--- Full Analysis Complete ---")
    
    # --- CRITICAL: Adding the 'sentiment' column to the DataFrame ---
    df['sentiment'] = sentiments 
    
    # Create the aspects DataFrame
    aspects_df = pd.DataFrame(all_extracted_aspects)

    if aspects_df.empty:
        print("Warning: No aspects were extracted. Check your API key and prompts.")
        # Do not exit, still save sentiment data if possible
    else:
        aspects_df['aspect'] = aspects_df['aspect'].str.lower().str.strip()

    # --- CRITICAL: Saving the DataFrame with the 'sentiment' column ---
    # This generates the file your Step 4 visualization script failed to read.
    df.to_csv("sentiment_results.csv", index=False)
    
    # Saving the aspects data
    aspects_df.to_csv("aspects_results.csv", index=False)
    
    print("Run Visualization.py to get results")