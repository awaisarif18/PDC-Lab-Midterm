import pandas as pd
import time
import string
import re
from collections import Counter
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from bs4 import BeautifulSoup
from mpi4py import MPI
import multiprocessing

# --- Configuration ---
NUM_CORES_PER_NODE = 4  # 4 cores per MPI node

# --- IMPORTANT: Sequential Time ---
# !! You MUST update this value from your Task 1 output !!
SEQUENTIAL_TIME = 49.90  # Example: 12.3 (seconds)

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

# --- Worker Function for Multiprocessing ---
# This is the *same* worker as in Task 2.
# It will be used by the multiprocessing pool on *both* MPI nodes.
def process_chunk(review_chunk):
    """
    Processes a list of reviews.
    This function is executed in a separate process.
    """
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
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()

    if size != 2:
        if rank == 0:
            print("Error: This hybrid script must be run with exactly 2 MPI processes.")
            print(f"Example: mpiexec -n 2 python {__file__}")
        # Abort all processes if not run with n=2
        comm.Abort()

    # --- Variable Initialization ---
    my_data = None
    total_reviews = 0
    total_start_time = 0.0

    if rank == 0:
        print(f"Starting Task 4: Hybrid (2 MPI nodes x {NUM_CORES_PER_NODE} cores)...")
        # --- Rank 0 (Master) ---
        total_start_time = MPI.Wtime()  # Use MPI's timer for wall-clock time
        
        filename = 'IMDB Dataset.csv'
        try:
            df = pd.read_csv(filename)
            total_reviews = len(df)
            
            # 1. Filter data for positive and negative
            positive_reviews = df[df['sentiment'] == 'positive']['review'].tolist()
            negative_reviews = df[df['sentiment'] == 'negative']['review'].tolist()
            
            # 2. Send negative reviews to Rank 1
            print(f"Rank 0: Sending {len(negative_reviews)} negative reviews to Rank 1...")
            comm.send(negative_reviews, dest=1, tag=11)
            
            # 3. Keep positive reviews for itself
            my_data = positive_reviews
            
        except FileNotFoundError:
            print(f"Error: The file '{filename}' was not found.")
            # Send empty lists to prevent Rank 1 from hanging
            comm.send([], dest=1, tag=11)
            my_data = []

    elif rank == 1:
        # --- Rank 1 (Worker) ---
        # 1. Receive negative reviews from Rank 0
        print("Rank 1: Waiting to receive negative reviews from Rank 0...")
        my_data = comm.recv(source=0, tag=11)
        print(f"Rank 1: Received {len(my_data)} reviews.")

    # --- Start processing on both nodes ---
    # 'comm.Barrier()' ensures both ranks have finished sending/receiving
    # before they start processing.
    comm.Barrier()
    
    node_start_time = time.perf_counter()
    
    # Each node (rank 0 and rank 1) now processes 'my_data'
    # using its *own* 4-core multiprocessing pool.
    
    if len(my_data) > 0:
        # Split this rank's data into chunks for its local pool
        chunks = [my_data[i::NUM_CORES_PER_NODE] for i in range(NUM_CORES_PER_NODE)]
        
        # Create the local pool
        with multiprocessing.Pool(processes=NUM_CORES_PER_NODE) as pool:
            # Each node's pool maps 'process_chunk' to its 'chunks'
            results = pool.map(process_chunk, chunks)
            
        # Merge the results *from the local pool*
        node_counts = Counter()
        for res in results:
            node_counts.update(res)
    else:
        # Handle case where there's no data (e.g., file not found)
        node_counts = Counter()

    node_end_time = time.perf_counter()
    node_total_time = node_end_time - node_start_time

    # --- Gather Final Results ---
    if rank == 1:
        # --- Rank 1 sends its results to Rank 0 ---
        print(f"Rank 1: Sending final counts and time to Rank 0...")
        comm.send(node_counts, dest=0, tag=22)
        comm.send(node_total_time, dest=0, tag=33)
        
    elif rank == 0:
        # --- Rank 0 receives, merges, and prints ---
        print(f"Rank 0: Receiving final counts from Rank 1...")
        negative_counts = comm.recv(source=1, tag=22)
        node1_time = comm.recv(source=1, tag=33)
        
        node0_time = node_total_time
        
        print(f"Rank 0: Merging positive and negative counts...")
        # 'node_counts' on Rank 0 is the positive counts
        total_counts = node_counts + negative_counts
        
        top_20_words = total_counts.most_common(20)
        
        total_end_time = MPI.Wtime()
        
        # --- Calculate Times ---
        hybrid_total_time = total_end_time - total_start_time
        # Comm overhead is the total time minus the time of the *slowest* node
        communication_overhead = hybrid_total_time - max(node0_time, node1_time)
        
        if SEQUENTIAL_TIME <= 0:
            print("\n!! WARNING: SEQUENTIAL_TIME is not set. Speedup cannot be calculated. !!\n")
            speedup = 0.0
        else:
            speedup = SEQUENTIAL_TIME / hybrid_total_time
        
        # --- Print Final Output ---
        print("-" * 30)
        print(f"Node 0 (positive): processed {len(my_data)} reviews in {node0_time:.2f}s")
        print(f"Node 1 (negative): processed {len(negative_counts.keys())} reviews in {node1_time:.2f}s") # A bit of a hack to get a number
        print(f"Communication overhead: {communication_overhead:.2f}s")
        print(f"Hybrid total time: {hybrid_total_time:.2f}s")
        print(f"Top 20 words (combined): {top_20_words}")
        print(f"Hybrid speedup: {speedup:.2f}x vs Sequential")
        print("-" * 30)

if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
