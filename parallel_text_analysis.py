import pandas as pd
import time
import string
import re
from collections import Counter
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from bs4 import BeautifulSoup
import multiprocessing  # The main library for this task

# --- Configuration ---
NUM_CORES = 8  # As specified in the exam

# --- IMPORTANT: Sequential Time ---
# !! You MUST update this value from your Task 1 output !!
SEQUENTIAL_TIME =  49.90  # Example: 12.3 (seconds)

# --- Text Cleaning Function ---
# This is identical to the one in Task 1
def clean_text(text):
    text = BeautifulSoup(text, "html.parser").get_text()
    text = text.lower()
    translator = str.maketrans('', '', string.punctuation)
    text = text.translate(translator)
    text = re.sub(r'\d+', '', text)
    tokens = word_tokenize(text)
    # Note: We do *not* remove stopwords here.
    # The worker function will do it after loading its own copy.
    return tokens

# --- Worker Function for Parallel Processing ---
# This function will be run by each of the 8 processes in the pool.
# It receives a *chunk* (a list) of reviews to process.
def process_chunk(review_chunk):
    """
    Processes a list of reviews.
    This function is executed in a separate process.
    """
    # **CRITICAL**: Each process must load its own copy of stopwords.
    # You cannot share the set from the main process.
    stop_words = set(stopwords.words('english'))
    
    # This Counter will only store counts for this chunk
    local_counts = Counter()
    
    for review in review_chunk:
        # We clean the text
        tokens = clean_text(review)
        
        # We remove stopwords and update the local counter
        cleaned_tokens = [word for word in tokens if word not in stop_words]
        local_counts.update(cleaned_tokens)
        
    # Return the results (the word counts) for this chunk
    return local_counts

# --- Main Execution ---
def main():
    print(f"Starting Task 2: Multiprocessing ({NUM_CORES} cores)...")
    
    # Record the start time
    start_time = time.perf_counter()
    
    # Load the dataset
    filename = 'IMDB Dataset.csv'
    try:
        df = pd.read_csv(filename)
    except FileNotFoundError:
        print(f"Error: The file '{filename}' was not found.")
        return

    reviews = df['review'].tolist()
    
    # --- Split data into chunks ---
    # We create NUM_CORES (8) chunks.
    # This method "stripes" the data:
    # Chunk 0 gets reviews 0, 8, 16, ...
    # Chunk 1 gets reviews 1, 9, 17, ...
    # This distributes the data evenly.
    chunks = [reviews[i::NUM_CORES] for i in range(NUM_CORES)]
    
    # --- Create the Process Pool ---
    # 'with' statement handles pool setup and teardown automatically
    print(f"Creating a pool with {NUM_CORES} processes...")
    with multiprocessing.Pool(processes=NUM_CORES) as pool:
        
        # 'pool.map' applies the 'process_chunk' function to each
        # item in the 'chunks' list.
        # It blocks until all processes are done and returns a list of results.
        # 'results' will be a list of 8 Counter objects.
        print("Distributing work to all processes...")
        results = pool.map(process_chunk, chunks)
        print("Work complete. Merging results...")

    # --- Merge Results ---
    # All parallel work is done. Now, back in the main process:
    # We merge the 8 Counter objects into one.
    total_counts = Counter()
    for local_counts in results:
        total_counts.update(local_counts)
        
    # Get the 20 most common words from the merged counts
    top_20_words = total_counts.most_common(20)
    
    # Record the end time
    end_time = time.perf_counter()
    
    # Calculate duration and speedup
    total_time = end_time - start_time
    
    if SEQUENTIAL_TIME <= 0:
        print("\n!! WARNING: SEQUENTIAL_TIME is not set. Speedup cannot be calculated. !!")
        print("!! Edit the script and set SEQUENTIAL_TIME to your result from Task 1. !!\n")
        speedup = 0.0
    else:
        speedup = SEQUENTIAL_TIME / total_time
    
    # --- Print the Output ---
    print("-" * 30)
    print(f"Multiprocessing ({NUM_CORES} cores): processed {len(reviews)} reviews in {total_time:.2f}s")
    print(f"Top 20 words: {top_20_words}")
    print(f"Speedup: {speedup:.2f}x")
    print("-" * 30)

if __name__ == "__main__":
    # On Windows, multiprocessing requires this 'freeze_support'
    multiprocessing.freeze_support()
    main()
