"""
Advanced Models Example
examples/05_advanced_models.py
"""

import sys
from pathlib import Path
import pandas as pd

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root / 'src'))


def main():
    """Demonstrate advanced models"""
    print("="*60)
    print("ADVANCED OPTIMIZATION MODELS")
    print("="*60)
    
    from fleet_optimization import OptimizationProblem
    from optimization_models import (
        RouteProfitabilityAnalyzer,
        MultiObjectiveOptimizer,
        RollingHorizonOptimizer
    )
    
    # Create problem
    flights = pd.DataFrame({
        'Origin Airport': ['ATL', 'JFK', 'LAX']*20,
        'Destination Airport': ['JFK', 'LAX', 'ATL']*20,
        'Date': pd.date_range('2024-09-01', periods=60)
    })
    
    problem = OptimizationProblem(
        problem_id='advanced_demo',
        problem_type='fleet_assignment',
        flights=flights,
        fleet=pd.DataFrame({'tail_number': [f'N{i:03d}' for i in range(5)]})
    )
    
    # 1. Route Profitability
    print("\n1. Route Profitability Analysis")
    print("-"*40)
    profitability = RouteProfitabilityAnalyzer(problem)
    report = profitability.generate_profitability_report()
    print(report[:500])  # First 500 chars
    
    # 2. Multi-Objective
    print("\n2. Multi-Objective Optimization")
    print("-"*40)
    multi_opt = MultiObjectiveOptimizer(problem)
    print("✅ Multi-objective optimizer created")
    
    # 3. Rolling Horizon
    print("\n3. Rolling Horizon Planning")
    print("-"*40)
    rolling = RollingHorizonOptimizer(problem)
    print(f"✅ Window size: {rolling.window_size_days} days")
    
    print("\n" + "="*60)
    print("ADVANCED MODELS COMPLETE")
    print("="*60)


if __name__ == "__main__":
    main()
