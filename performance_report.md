# **PDC Lab Midterm: Performance Report**

Author: Muhammad Awais Arif (C:\\Users\\Awais)  
Date: October 30, 2025

## **1\. Introduction**

This report details the performance comparison of four different computing paradigms for a natural language processing (NLP) task: analyzing the sentiment of 50,000 movie reviews. The goal was to measure the speedup gained by moving from a single-core sequential process to multi-core parallel, distributed (MPI), and hybrid (MPI \+ multi-core) models.

## **2\. System Specifications**

* **CPU:** AMD Ryzen 7 4800H with Radeon Graphics  
* **Total Cores:** 8  
* **Logical Processors (Threads):** 16  
* **RAM:** 16 GB  
* **MPI Implementation:** Microsoft MPI  
* **Python Version:** 3.13.7 (Assuming based on your environment, feel free to change)

## **3\. Performance Results**

The following table summarizes the execution times for processing all 50,000 reviews.

| Task Model | Cores / Nodes Used | Execution Time (s) | Speedup (vs. Sequential) |
| :---- | :---- | :---- | :---- |
| **Sequential** | 1 Core | **49.90** | 1.00x |
| **Parallel (Multiprocessing)** | 8 Cores (Full CPU) | **8.38** | 5.96x |
| **Distributed (MPI)** | 1 Node (1 Core) | **38.17** | 1.31x |
| **Hybrid (MPI \+ Multiprocessing)** | 2 Nodes x 4 Cores (8 Cores total) | **8.05** | 6.20x |

## **4\. Performance Graph**

![alt text](performance_chart.png)

## **5\. Analysis & Conclusion**

* **Your Analysis:** The sequential model was, as expected, the slowest at **49.90s**. The full parallel model provided a significant **5.96x speedup** by utilizing all 8 available CPU cores. This demonstrates the effectiveness of data parallelism on a single machine for this task.  
* **Overhead:** The MPI task, when run on only a single node, was much slower than the parallel model. At **38.17s**, it was only slightly faster than the sequential version, indicating that the setup and overhead of MPI are not beneficial without actual distribution across multiple nodes.  
* **Conclusion:** In conclusion, the **Hybrid model was the fastest overall at 8.05s**, achieving the highest speedup of **6.20x**. Interestingly, both the Hybrid and Parallel models used the same total number of 8 cores. The Hybrid model's slight edge (8.05s vs 8.38s) suggests that splitting the data load in half (Task Parallelism) and reducing memory pressure on a single process, even with the added MPI communication overhead, was more efficient than a single process managing all 8 cores.