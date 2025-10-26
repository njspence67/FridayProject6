#from openai import OpenAI
#from dotenv import load_dotenv
#import os
#load_dotenv()
#apikey = os.getenv("OPENAI_API_KEY")

#userQuestion = input("Welcome to OpenAi's GPT-5 model. What would you like to ask? ")

#client = OpenAI(
#    api_key = apikey
#)

#response = client.responses.create(
#    model = "gpt-5",
#    input = userQuestion
#)

#print(response.output_text)

import sqlite3
import pandas as pd
import os
import time
from dotenv import load_dotenv
from openai import OpenAI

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

# --- NEW FUNCTION (Tip A-b) ---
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
            model="gpt-3.5-turbo",  # Using a fast and cost-effective model
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": text}
            ],
            temperature=0,      # Set to 0 for deterministic, classificaton tasks
            max_tokens=10       # We only need one word
        )
        
        sentiment = response.choices[0].message.content.strip().replace("'", "")
        
        # Basic validation to ensure we get one of the three expected words
        if sentiment in ['Positive', 'Negative', 'Neutral']:
            return sentiment
        else:
            print(f"Warning: Received unexpected response from API: '{sentiment}'. Defaulting to 'Neutral'.")
            return 'Neutral'
            
    except Exception as e:
        print(f"Error during API call for review: {e}")
        return 'Error'  # Return 'Error' to track failed analyses

# --- Main execution ---
if __name__ == "__main__":
    
    # 1. Load API Key
    api_key = load_api_key()
    
    # Check if API key loaded before proceeding
    if not api_key:
        exit() # Stop the script if the key is missing

    # --- !!! IMPORTANT - CHECK THESE VALUES !!! ---
    db_name = "feedback.db"
    table_name = "reviews"      # <-- Change this if your table is named differently
    review_column = "review_text" # <-- Change this to your review column name
    # ---

    # 2. Load Data
    df = load_data(db_name, table_name)
    
    if df is None or review_column not in df.columns:
        print("Exiting script. Please fix data loading issues.")
        exit()
        
    print(f"\nSuccessfully loaded {len(df)} reviews from '{table_name}'.")

    # --- Step 2: Perform Sentiment Analysis (Tip A-c) ---
    print("\nStarting sentiment analysis (this may take a few minutes)...")
    
    # Initialize the OpenAI client
    client = OpenAI(api_key=api_key)
    
    sentiments = []
    total_reviews = len(df)
    
    # Apply function to each review individually using a for loop
    for index, row in df.iterrows():
        review_text = row[review_column]
        
        # Print progress
        print(f"Processing review {index + 1}/{total_reviews}...")
        
        # Get sentiment
        sentiment = get_sentiment(client, review_text)
        sentiments.append(sentiment)
        
        # Add a small delay to avoid hitting API rate limits
        # You can make this smaller (e.g., 0.2) or remove if you have a paid plan
        time.sleep(0.5) 
        
    # Add the sentiments as a new column to the DataFrame
    df['sentiment'] = sentiments
    
    print("\n--- Sentiment Analysis Complete ---")
    
    # Show the first 5 rows with the new 'sentiment' column
    print("--- Reviews with Sentiment (First 5) ---")
    pd.set_option('display.max_colwidth', 50) # Shorten text display for a cleaner table
    print(df[[review_column, 'sentiment']].head())
    
    # Show the overall distribution of sentiments
    print("\n--- Sentiment Distribution ---")
    print(df['sentiment'].value_counts())