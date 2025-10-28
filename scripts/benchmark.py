"""Performance benchmarking script"""
import time
import pandas as pd
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from fleet_optimization import FleetOptimizer, OptimizationProblem

def benchmark_solvers(problem_sizes=[100, 500, 1000]):
    """Benchmark solver performance"""
    results = []
    
    for size in problem_sizes:
        print(f"\nBenchmarking {size} flights...")
        # Create test problem
        # ... benchmark code
        
    return pd.DataFrame(results)

if __name__ == "__main__":
    results = benchmark_solvers()
    print(results)
    results.to_csv('benchmark_results.csv', index=False)
