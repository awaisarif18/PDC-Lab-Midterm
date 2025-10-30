import pandas as pd
import time
import string
import re
from collections import Counter
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from bs4 import BeautifulSoup
from mpi4py import MPI  # The MPI library

# --- IMPORTANT: Sequential Time ---
# !! You MUST update this value from your Task 1 output !!
SEQUENTIAL_TIME =  49.90  # Example: 12.3 (seconds)

# --- Text Cleaning Function ---
# Identical to the one in Task 1
def clean_text(text):
    text = BeautifulSoup(text, "html.parser").get_text()
    text = text.lower()
    translator = str.maketrans('', '', string.punctuation)
    text = text.translate(translator)
    text = re.sub(r'\d+', '', text)
    tokens = word_tokenize(text)
    return tokens

# --- Worker Function for MPI ---
# This function is run by *every* MPI rank
def process_chunk_mpi(review_chunk):
    """
    Processes a list of reviews.
    This function is executed in its own MPI process.
    """
    # Each process loads its own stopwords
    stop_words = set(stopwords.words('english'))
    
    local_counts = Counter()
    
    for review in review_chunk:
        tokens = clean_text(review)
        cleaned_tokens = [word for word in tokens if word not in stop_words]
        local_counts.update(cleaned_tokens)
        
    return local_counts

# --- Main Execution ---
def main():
    # --- MPI Initialization ---
    comm = MPI.COMM_WORLD  # Get the "communicator"
    rank = comm.Get_rank()  # Get our process ID (0, 1, 2, or 3)
    size = comm.Get_size()  # Get the total number of processes (e.g., 4)

    if rank == 0:
        print(f"Starting Task 3: MPI ({size} nodes)...")
        # --- Rank 0 (Master) setup ---
        start_time = time.perf_counter()  # Only rank 0 measures time
        
        # Load the dataset
        filename = 'IMDB Dataset.csv'
        try:
            df = pd.read_csv(filename)
            reviews = df['review'].tolist()
            
            # Split data into 'size' chunks (e.g., 4)
            chunks = [reviews[i::size] for i in range(size)]
            
        except FileNotFoundError:
            print(f"Error: The file '{filename}' was not found.")
            # If file not found, send empty list to other nodes
            # to prevent them from hanging
            chunks = [[] for _ in range(size)]
            
    else:
        # --- Other Ranks (Workers) setup ---
        # These variables only exist on rank 0, so we set them to None
        # on other ranks.
        chunks = None
        reviews = None # To get len(reviews) later

    # --- Scatter Data ---
    # comm.scatter sends one item from the 'chunks' list to each rank.
    # 'chunk' (lowercase) is the *local* chunk this specific rank receives.
    # root=0 means only rank 0 has the 'chunks' list.
    if rank == 0: print(f"Rank 0: Scattering {len(reviews)} reviews to {size} nodes...")
    chunk = comm.scatter(chunks, root=0)
    
    # --- Parallel Processing ---
    # All ranks (0, 1, 2, 3) execute this line in parallel.
    # Each one processes its *own* 'chunk'.
    # print(f"Rank {rank}: Processing {len(chunk)} reviews...")
    local_counts = process_chunk_mpi(chunk)
    
    # --- Gather Results ---
    # comm.gather collects the return value ('local_counts') from all
    # ranks and sends them back to rank 0.
    # 'all_counts_list' will be a list of 4 Counter objects *on rank 0*.
    # On all other ranks, it will be None.
    if rank == 0: print(f"Rank 0: Gathering results...")
    all_counts_list = comm.gather(local_counts, root=0)
    
    # --- Merge and Print (Rank 0 only) ---
    if rank == 0:
        print("Rank 0: Merging results...")
        
        # Merge the list of Counters
        total_counts = Counter()
        for counts in all_counts_list:
            total_counts.update(counts)
            
        top_20_words = total_counts.most_common(20)
        
        end_time = time.perf_counter()
        
        # Calculate duration and speedup
        total_time = end_time - start_time
        
        if SEQUENTIAL_TIME <= 0:
            print("\n!! WARNING: SEQUENTIAL_TIME is not set. Speedup cannot be calculated. !!\n")
            speedup = 0.0
        else:
            speedup = SEQUENTIAL_TIME / total_time

        # --- Print the Output ---
        print("-" * 30)
        print(f"MPI ({size} nodes): processed {len(reviews)} reviews in {total_time:.2f}s")
        print(f"Top 20 words: {top_20_words}")
        print(f"Speedup: {speedup:.2f}x")
        print("-" * 30)

if __name__ == "__main__":
    main()
