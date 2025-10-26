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
#do not delete above
# ... (Keep all imports and the load_api_key and load_data functions above this line) ...

# Remove the old get_sentiment function
# Keep the new get_sentiment function if you want to run it again, but for now, we'll focus on the extraction.

# --- NEW FUNCTION FOR ASPECT EXTRACTION (Tip B-a) ---
def extract_aspects(client, text):
    """
    Extracts specific aspects and their sentiments from a single text review 
    using the OpenAI API, formatted as a JSON list.
    
    Returns: A list of dictionaries (or an empty list if extraction fails).
    """
    system_prompt = f"""
    You are an expert feature extraction AI. Your task is to analyze the customer review below 
    for the Apple Vision Pro. Identify specific product aspects (e.g., 'comfort', 'price', 
    'screen resolution', 'apps') mentioned and determine the customer's sentiment 
    towards that specific aspect.
    
    Format your output STRICTLY as a JSON list of objects. Each object must have 
    two keys: 'aspect' (the feature) and 'aspect_sentiment' ('Positive', 'Negative', or 'Neutral').
    
    Example Output:
    [
        {{"aspect": "price", "aspect_sentiment": "Negative"}},
        {{"aspect": "spatial computing", "aspect_sentiment": "Positive"}}
    ]
    
    If no relevant aspects are mentioned, return an empty JSON list: [].
    """
    
    try:
        response = client.chat.completions.create(
            model="gpt-3.5-turbo-1106", # Using a model with better JSON mode support
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": text}
            ],
            temperature=0,
        )
        
        # The API is requested to return a JSON object, but we need to parse its content
        json_content = response.choices[0].message.content.strip()
        
        # The prompt asks for a JSON list, so we'll try to parse it
        import json
        
        # Check if the content is wrapped in a top-level object (a common API behavior)
        if json_content.startswith('{') and 'results' in json_content:
            data = json.loads(json_content)
            return data.get('results', [])
        else:
            # Assume the content is the direct JSON list
            return json.loads(json_content)
            
    except Exception as e:
        print(f"Error during aspect extraction API call for review: {e}")
        return [] # Return empty list on failure

# --- Main execution (Updated to include Aspect Extraction) ---
if __name__ == "__main__":
    
    # 1. Load API Key
    api_key = load_api_key()
    
    if not api_key:
        exit() 

    # --- !!! IMPORTANT - CHECK THESE VALUES !!! ---
    db_name = "feedback.db"
    table_name = "reviews"      
    review_column = "review_text" 
    # ---

    # 2. Load Data
    df = load_data(db_name, table_name)
    
    if df is None or review_column not in df.columns:
        print("Exiting script. Please fix data loading issues.")
        exit()
        
    print(f"\nSuccessfully loaded {len(df)} reviews from '{table_name}'.")

    # Initialize the OpenAI client
    client = OpenAI(api_key=api_key)
    
    # --- Aspect Extraction (Tip B-b) ---
    print("\nStarting aspect extraction (this may take a few minutes)...")
    
    # Initialize a list to hold all extracted aspects from all reviews
    all_extracted_aspects = []
    total_reviews = len(df)
    
    # Loop through each review and apply the extraction function
    for index, row in df.iterrows():
        review_text = row[review_column]
        
        print(f"Extracting aspects for review {index + 1}/{total_reviews}...")
        
        # Get the list of aspects for this single review
        aspects_list = extract_aspects(client, review_text)
        
        # Extend the master list with the results from this review
        all_extracted_aspects.extend(aspects_list)
        
        # Add a small delay to avoid hitting API rate limits
        time.sleep(0.5) 
        
    print("\n--- Aspect Extraction Complete ---")
    
    # ... after the for loop finishes ...
    print("\n--- Raw Extracted Data Sample (First 5 Items) ---")
    print(all_extracted_aspects[:5]) # This will show you the exact format of the dictionaries

    # --- Step 3.5: Clean and Process Extracted Aspects (Tips B-c & B-d) ---
    # Create a new DataFrame from the list of all extracted aspects
    aspects_df = pd.DataFrame(all_extracted_aspects)

    if aspects_df.empty:
        print("Warning: No aspects were extracted. Check your API key and prompts.")
        exit()

    # Tip B-c: Basic cleaning (lower case and strip whitespace)
    aspects_df['aspect'] = aspects_df['aspect'].str.lower().str.strip()
    
    # Tip B-d: Aspects are already tagged with sentiment due to the extraction process
    
    # Display the result
    print(f"Total individual aspects extracted: {len(aspects_df)}")
    print("\n--- Extracted Aspects with Sentiment (First 10) ---")
    print(aspects_df.head(10))
    
    # Save the results to a CSV so we don't need to re-run the API calls
    df.to_csv("sentiment_results.csv", index=False)
    aspects_df.to_csv("aspects_results.csv", index=False)
    
    print("\nResults saved to sentiment_results.csv and aspects_results.csv.")