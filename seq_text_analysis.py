import nltk
nltk.download('punkt_tab')

import pandas as pd  # For reading the CSV file
import time  # For timing the execution
import string  # For getting punctuation characters
import re  # For regular expressions (to remove numbers)
from collections import Counter  # For counting word frequencies efficiently
from nltk.corpus import stopwords  # For getting the list of common stopwords
from nltk.tokenize import word_tokenize  # For splitting text into words (tokens)
from bs4 import BeautifulSoup  # For removing HTML tags (like <br />)

# --- Text Cleaning Function ---
# This function takes a raw review string and returns a list of clean tokens.
def clean_text(text):
    """
    Cleans a single text string by:
    1. Removing HTML tags
    2. Lowercasing
    3. Removing punctuation
    4. Removing numbers
    5. Tokenizing
    6. Removing stopwords
    """
    # 1. Remove HTML tags (e.g., <br />)
    text = BeautifulSoup(text, "html.parser").get_text()
    
    # 2. Convert to lowercase
    text = text.lower()
    
    # 3. Remove punctuation
    # We create a translation table that maps each punctuation character to None
    translator = str.maketrans('', '', string.punctuation)
    text = text.translate(translator)
    
    # 4. Remove numbers
    text = re.sub(r'\d+', '', text)
    
    # 5. Tokenize the text (split into a list of words)
    tokens = word_tokenize(text)
    
    # 6. Remove stopwords
    # Load stopwords (this is fast, but in parallel code, we do it in the worker)
    stop_words = set(stopwords.words('english'))
    
    # We keep only words that are not in the stop_words set
    cleaned_tokens = [word for word in tokens if word not in stop_words]
    
    return cleaned_tokens

# --- Main Execution ---
def main():
    print("Starting Task 1: Sequential Text Analysis...")
    
    # Record the start time
    start_time = time.perf_counter()
    
    # Define the dataset filename
    filename = 'IMDB Dataset.csv'
    
    try:
        # Load the dataset using pandas
        df = pd.read_csv(filename)
    except FileNotFoundError:
        print(f"Error: The file '{filename}' was not found.")
        print("Please make sure it's in the same directory as the script.")
        return

    # Get the 'review' column as a list of strings
    reviews = df['review'].tolist()
    
    # Initialize an empty list to store all tokens from all reviews
    all_tokens = []
    
    # Process each review one by one (sequentially)
    for review in reviews:
        cleaned_tokens = clean_text(review)
        # Add the tokens from this review to our master list
        all_tokens.extend(cleaned_tokens)
        
    # Count the frequency of all tokens
    word_counts = Counter(all_tokens)
    
    # Get the 20 most common words
    top_20_words = word_counts.most_common(20)
    
    # Record the end time
    end_time = time.perf_counter()
    
    # Calculate the total duration
    total_time = end_time - start_time
    
    # --- Print the Output ---
    # This format matches the exam's expected output
    print("-" * 30)
    print(f"Sequential: processed {len(reviews)} reviews in {total_time:.2f}s")
    print(f"Top 20 words: {top_20_words}")
    print("-" * 30)

# This standard Python construct ensures that main() is called
# only when the script is executed directly (not imported)
if __name__ == "__main__":
    main()
