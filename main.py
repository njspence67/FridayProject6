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
from dotenv import load_dotenv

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
        # Create a connection to the database
        conn = sqlite3.connect(db_file)
        
        # Define the SQL query to select all data from the table
        query = f"SELECT * FROM {table_name}"
        
        # Execute the query and load data into a pandas DataFrame
        df = pd.read_sql_query(query, conn)
        
        # Close the connection
        conn.close()
        
        return df
    except Exception as e:
        print(f"An error occurred loading data from '{db_file}': {e}")
        print(f"Please check your database file ('{db_file}') and table name ('{table_name}').")
        return None

# --- Main execution ---
if __name__ == "__main__":
    
    # 1. Load API Key
    api_key = load_api_key()
    
    if api_key:
        # 2. Load Data from Database
        
        # --- !!! IMPORTANT - CHECK THESE VALUES !!! ---
        # You may need to change these values based on your .db file
        db_name = "feedback.db"
        table_name = "reviews"      # <-- Change this if your table is named differently
        review_column = "review_text" # <-- Change this to your review column name
        # ---

        df = load_data(db_name, table_name)
        
        if df is not None:
            print(f"\nSuccessfully loaded {len(df)} reviews from '{table_name}'.")
            
            # Check if the review column exists
            if review_column in df.columns:
                print(f"--- Displaying first 5 reviews from column: '{review_column}' ---")
                # Set display option to show full text
                pd.set_option('display.max_colwidth', None)
                print(df[review_column].head())
            else:
                print(f"Error: Column '{review_column}' not found in the table.")
                print(f"Available columns are: {list(df.columns)}")
                print("Please update the 'review_column' variable in the script.")