import matplotlib.pyplot as plt
import numpy as np

# --- !!! TO-DO: PASTE YOUR 4 NUMBERS HERE !!! ---
#
# Find the execution times from your terminal for:
# 1. Sequential (seq_text_analysis.py)
# 2. Parallel (parallel_text_analysis.py)
# 3. MPI (mpi_text_analysis.py)
# 4. Hybrid (hybrid_text_pipeline.py)
#
# Replace the placeholder numbers below with your actual results.
# The 49.90 from your sequential run is already filled in!
#
YOUR_TIMES = [
    49.90,   # 1. Sequential
    8.38,   # 2. Parallel (REPLACE ME)
    38.17,   # 3. MPI (REPLACE ME)
    8.05     # 4. Hybrid (REPLACE ME)
]
# ----------------------------------------------------


# --- Graphing Logic (No need to edit below) ---

task_names = [
    'Sequential\n(1 Core)', 
    'Parallel\n(4 Cores)', 
    'MPI\n(2 Nodes)', 
    'Hybrid\n(2 Nodes x 4 Cores)'
]
sequential_time = YOUR_TIMES[0]

# Calculate speedup
speedups = [sequential_time / t for t in YOUR_TIMES]

# Create figure and two subplots (one for time, one for speedup)
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 12))
fig.suptitle('PDC Text Analysis Performance', fontsize=18, fontweight='bold')

# --- Plot 1: Execution Time ---
colors = ['#FF6347', '#4682B4', '#32CD32', '#FFD700']
bars = ax1.bar(task_names, YOUR_TIMES, color=colors, width=0.6)
ax1.set_ylabel('Execution Time (seconds)', fontsize=12, fontweight='bold')
ax1.set_title('Total Execution Time Comparison', fontsize=14)
ax1.set_ylim(0, max(YOUR_TIMES) * 1.1) # Add 10% space at the top
ax1.grid(axis='y', linestyle='--', alpha=0.7)

# Add time labels on top of bars
for bar in bars:
    height = bar.get_height()
    ax1.text(
        bar.get_x() + bar.get_width() / 2.0, 
        height, 
        f'{height:.2f}s', 
        ha='center', 
        va='bottom',
        fontweight='bold'
    )

# --- Plot 2: Speedup ---
bars2 = ax2.bar(task_names, speedups, color=colors, width=0.6)
ax2.set_ylabel('Speedup (Factor)', fontsize=12, fontweight='bold')
ax2.set_title(f'Speedup vs. Sequential ({sequential_time:.2f}s)', fontsize=14)
ax2.set_ylim(0, max(speedups) * 1.1) # Add 10% space at the top
ax2.grid(axis='y', linestyle='--', alpha=0.7)

# Add speedup labels on top of bars
for bar in bars2:
    height = bar.get_height()
    ax2.text(
        bar.get_x() + bar.get_width() / 2.0, 
        height, 
        f'{height:.2f}x', 
        ha='center', 
        va='bottom',
        fontweight='bold'
    )

# --- Save and Show ---
plt.tight_layout(rect=[0, 0.03, 1, 0.95]) # Adjust for suptitle
output_filename = 'performance_chart.png'
plt.savefig(output_filename)

print(f"Graph saved as '{output_filename}'")
print("Displaying graph. Close the window to exit.")

# Show the plot
plt.show()
