"""
Optimization in High-Performance Computing: Data Locality and Vectorization
This script demonstrates the performance difference between unoptimized data structures
(Array of Structures) and optimized data structures (Structure of Arrays) in Python.
"""

import time
import numpy as np
import math

def unoptimized_execution(data_size):
    """
    Simulates an unoptimized Array of Structures (AoS).
    In Python, a list of tuples stores pointers to objects scattered in memory.
    This leads to poor spatial locality and frequent CPU cache misses.
    """
    print("Initializing Unoptimized Data (AoS)...")
    # Creating a list of (x, y) tuples
    points = [(i * 0.1, i * 0.2) for i in range(data_size)]
    
    print("Executing Unoptimized Calculation...")
    start_time = time.time()
    
    # Calculating the Euclidean distance for each point iteratively
    # This prevents the CPU from using SIMD (Single Instruction, Multiple Data) instructions
    results = [math.sqrt(x**2 + y**2) for x, y in points]
    
    end_time = time.time()
    return end_time - start_time

def optimized_execution(data_size):
    """
    Simulates an optimized Structure of Arrays (SoA).
    Using NumPy arrays guarantees that data is stored in contiguous memory blocks.
    This maximizes cache hit rates and allows the CPU to vectorize the operations.
    """
    print("Initializing Optimized Data (SoA)...")
    # Storing x and y coordinates in separate, contiguous arrays
    x_coords = np.arange(data_size) * 0.1
    y_coords = np.arange(data_size) * 0.2
    
    print("Executing Optimized Calculation...")
    start_time = time.time()
    
    # Vectorized calculation: the CPU applies the operation to multiple data points simultaneously
    results = np.sqrt(x_coords**2 + y_coords**2)
    
    end_time = time.time()
    return end_time - start_time

if __name__ == "__main__":
    # 10 Million data points to stress the CPU and highlight HPC constraints
    DATA_SIZE = 10_000_000 
    
    print("-" * 50)
    print(f"HPC Data Structure Optimization Test (N={DATA_SIZE})")
    print("-" * 50)
    
    # Run Unoptimized
    unopt_duration = unoptimized_execution(DATA_SIZE)
    print(f"Unoptimized Execution Time: {unopt_duration:.4f} seconds\n")
    
    # Run Optimized
    opt_duration = optimized_execution(DATA_SIZE)
    print(f"Optimized Execution Time: {opt_duration:.4f} seconds\n")
    
    # Calculate and output the performance gain
    if opt_duration > 0:
        speedup = unopt_duration / opt_duration
        print("-" * 50)
        print(f"Performance Improvement: The optimized structure is {speedup:.2f}x faster.")
        print("-" * 50)