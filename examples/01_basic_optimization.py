"""
Basic Fleet Optimization Example
examples/01_basic_optimization.py

Demonstrates basic fleet assignment optimization
"""

import sys
from pathlib import Path
from datetime import datetime, timedelta
import pandas as pd

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root / 'src'))

from fleet_optimization import (
    OptimizationProblem,
    FleetOptimizer,
    FleetAssignmentSolver
)


def create_sample_data():
    """Create sample flight and fleet data"""
    print("Creating sample data...")
    
    # Sample flights
    dates = pd.date_range('2024-09-01', periods=30)
    routes = [
        ('ATL', 'JFK'), ('ATL', 'LAX'), ('ATL', 'ORD'),
        ('JFK', 'ATL'), ('JFK', 'LAX'), ('LAX', 'ATL'),
        ('LAX', 'ORD'), ('ORD', 'ATL'), ('ORD', 'JFK')
    ]
    
    flights_data = []
    for i, date in enumerate(dates):
        for j, (origin, dest) in enumerate(routes):
            flights_data.append({
                'Origin Airport': origin,
                'Destination Airport': dest,
                'Date': date,
                'Flight Number': f'DL{1000 + i*10 + j}',
                'Tail Number': f'N{100 + (i*10+j)%20:03d}DAL',
                'Scheduled departure time': f'{6 + j:02d}:00',
                'Scheduled elapsed time (Minutes)': 90 + j*10,
                'Aircraft Type': 'Boeing 737-800'
            })
    
    df_flights = pd.DataFrame(flights_data)
    
    # Sample fleet
    fleet_data = []
    for i in range(20):
        fleet_data.append({
            'tail_number': f'N{100+i:03d}DAL',
            'seating_capacity': 162,
            'aircraft_type': 'Boeing 737-800'
        })
    
    df_fleet = pd.DataFrame(fleet_data)
    
    print(f"✅ Created {len(df_flights)} flights and {len(df_fleet)} aircraft")
    return df_flights, df_fleet


def example_1_basic_problem():
    """Example 1: Create and solve basic problem"""
    print("\n" + "="*60)
    print("EXAMPLE 1: Basic Fleet Assignment")
    print("="*60)
    
    # Create data
    df_flights, df_fleet = create_sample_data()
    
    # Create optimization problem
    print("\nCreating optimization problem...")
    problem = OptimizationProblem(
        problem_id='basic_example_001',
        problem_type='fleet_assignment',
        flights=df_flights,
        fleet=df_fleet,
        horizon_days=30,
        start_date=datetime(2024, 9, 1),
        end_date=datetime(2024, 9, 30)
    )
    
    # Display problem summary
    summary = problem.get_problem_summary()
    print("\n📊 Problem Summary:")
    for key, value in summary.items():
        print(f"  {key}: {value}")
    
    # Solve with greedy heuristic
    print("\n🚀 Solving with greedy heuristic...")
    solver = FleetAssignmentSolver(problem)
    solution = solver.solve_with_greedy()
    
    # Display solution summary
    sol_summary = solution.get_solution_summary()
    print("\n✅ Solution Summary:")
    for key, value in sol_summary.items():
        print(f"  {key}: {value}")
    
    return problem, solution


def example_2_compare_solvers():
    """Example 2: Compare different solvers"""
    print("\n" + "="*60)
    print("EXAMPLE 2: Compare Solvers")
    print("="*60)
    
    # Create data
    df_flights, df_fleet = create_sample_data()
    
    # Create problem
    problem = OptimizationProblem(
        problem_id='comparison_example',
        problem_type='fleet_assignment',
        flights=df_flights,
        fleet=df_fleet,
        horizon_days=30
    )
    
    solver = FleetAssignmentSolver(problem)
    
    # Solve with different methods
    print("\n1️⃣ Solving with Greedy...")
    greedy_solution = solver.solve_with_greedy()
    
    print("\n2️⃣ Solving with Local Search...")
    ls_solution = solver.solve_with_local_search(
        initial_solution=greedy_solution,
        max_iterations=20
    )
    
    # Compare results
    print("\n📊 Comparison:")
    print(f"\n{'Method':<15} {'Time (s)':<10} {'Cost':<15} {'Flights':<10}")
    print("-" * 50)
    print(f"{'Greedy':<15} {greedy_solution.solve_time_seconds:<10.2f} "
          f"${greedy_solution.objective_value:<14,.0f} "
          f"{len(greedy_solution.assignments):<10}")
    print(f"{'Local Search':<15} {ls_solution.solve_time_seconds:<10.2f} "
          f"${ls_solution.objective_value:<14,.0f} "
          f"{len(ls_solution.assignments):<10}")
    
    # Calculate improvement
    improvement = (greedy_solution.objective_value - ls_solution.objective_value) / greedy_solution.objective_value * 100
    print(f"\n💡 Local Search improved cost by {improvement:.1f}%")


def example_3_use_optimizer():
    """Example 3: Use FleetOptimizer wrapper"""
    print("\n" + "="*60)
    print("EXAMPLE 3: Using FleetOptimizer")
    print("="*60)
    
    # Create optimizer
    optimizer = FleetOptimizer()
    
    # Create data
    df_flights, df_fleet = create_sample_data()
    
    # Mock processor (normally you'd use AirlineDataProcessor)
    class MockProcessor:
        def __init__(self):
            self.df_flights = df_flights
    
    processor = MockProcessor()
    
    # Create problem through optimizer
    print("\nCreating problem...")
    problem = optimizer.create_problem(
        processor,
        start_date=datetime(2024, 9, 1),
        end_date=datetime(2024, 9, 30),
        problem_type='fleet_assignment'
    )
    
    print(f"✅ Problem created: {problem.problem_id}")
    
    # Solve
    print("\nSolving...")
    solution = optimizer.solve(problem, solver='greedy')
    
    print(f"✅ Solution created: {solution.solution_id}")
    
    # Save solution
    print("\nSaving solution...")
    saved_id = optimizer.save_solution(solution)
    print(f"✅ Solution saved: {saved_id}")
    
    # List solutions
    solutions_df = optimizer.list_solutions()
    print(f"\n📋 Found {len(solutions_df)} saved solutions")
    
    return optimizer, solution


def example_4_analyze_solution():
    """Example 4: Analyze solution in detail"""
    print("\n" + "="*60)
    print("EXAMPLE 4: Solution Analysis")
    print("="*60)
    
    # Create and solve problem
    df_flights, df_fleet = create_sample_data()
    problem = OptimizationProblem(
        problem_id='analysis_example',
        problem_type='fleet_assignment',
        flights=df_flights,
        fleet=df_fleet
    )
    
    solver = FleetAssignmentSolver(problem)
    solution = solver.solve_with_greedy()
    
    # Aircraft utilization
    print("\n✈️ Aircraft Utilization:")
    util = solution.get_aircraft_utilization()
    if not util.empty:
        print(util.head(10))
    
    # Route coverage
    print("\n🗺️ Route Coverage:")
    routes = solution.get_route_coverage()
    if not routes.empty:
        print(routes.head(10))
    
    # Daily timeline
    print("\n📅 Daily Assignment Timeline:")
    daily = solution.get_daily_assignments()
    if not daily.empty:
        print(daily.head(10))


def main():
    """Run all examples"""
    print("\n" + "="*70)
    print("BASIC FLEET OPTIMIZATION EXAMPLES")
    print("="*70)
    print("\nThese examples demonstrate basic fleet optimization capabilities")
    print("using greedy and local search heuristics")
    
    try:
        # Run examples
        example_1_basic_problem()
        example_2_compare_solvers()
        example_3_use_optimizer()
        example_4_analyze_solution()
        
        print("\n" + "="*70)
        print("✅ ALL EXAMPLES COMPLETED SUCCESSFULLY")
        print("="*70)
        print("\nNext steps:")
        print("  1. Try examples/02_complete_pipeline.py for full workflow")
        print("  2. Run streamlit dashboard: streamlit run src/or_planning_dashboard.py")
        print("  3. Explore advanced models in examples/05_advanced_models.py")
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
