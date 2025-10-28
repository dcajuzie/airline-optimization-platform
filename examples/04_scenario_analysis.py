"""
Scenario Analysis Example
examples/04_scenario_analysis.py

Demonstrates what-if analysis and sensitivity testing
"""

import sys
from pathlib import Path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root / 'src'))

from fleet_optimization import FleetOptimizer, OptimizationProblem, ScenarioAnalyzer
from datetime import datetime
import pandas as pd


def create_sample_problem():
    """Create sample optimization problem"""
    # Sample data
    flights_data = []
    for i in range(50):
        flights_data.append({
            'Origin Airport': 'ATL' if i % 2 == 0 else 'JFK',
            'Destination Airport': 'JFK' if i % 2 == 0 else 'LAX',
            'Date': datetime(2024, 9, 1 + i % 30),
            'Tail Number': f'N{100+i%10:03d}DAL'
        })
    
    fleet_data = [{'tail_number': f'N{i:03d}DAL', 'seating_capacity': 150} for i in range(100, 115)]
    
    return OptimizationProblem(
        problem_id='scenario_test',
        problem_type='fleet_assignment',
        flights=pd.DataFrame(flights_data),
        fleet=pd.DataFrame(fleet_data),
        horizon_days=30
    )


def main():
    """Run scenario analysis examples"""
    print("="*60)
    print("SCENARIO ANALYSIS & WHAT-IF TESTING")
    print("="*60)
    
    # Create optimizer and analyzer
    optimizer = FleetOptimizer()
    analyzer = ScenarioAnalyzer(optimizer)
    
    # Base problem
    problem = create_sample_problem()
    
    # Scenario 1: Cost-focused
    print("\n📊 Scenario 1: Cost Minimization Focus")
    scenario1 = analyzer.create_scenario(
        name='cost_focus',
        problem=problem,
        solver='greedy'
    )
    
    # Scenario 2: Balanced
    print("\n📊 Scenario 2: Balanced Approach")
    scenario2 = analyzer.create_scenario(
        name='balanced',
        problem=problem,
        solver='local_search',
        max_iterations=20
    )
    
    # Compare scenarios
    print("\n📈 Scenario Comparison:")
    comparison = analyzer.compare_scenarios(['cost_focus', 'balanced'])
    print(comparison)
    
    # Sensitivity analysis
    print("\n🔍 Sensitivity Analysis:")
    sensitivity = analyzer.run_sensitivity_analysis(
        problem,
        parameter='cost_weight',
        values=[0.4, 0.6, 0.8],
        solver='greedy'
    )
    print(sensitivity)
    
    print("\n✅ Scenario analysis complete!")


if __name__ == "__main__":
    main()
