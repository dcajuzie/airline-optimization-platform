"""Complete data-to-solution pipeline example"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from airline_processorv2 import AirlineDataProcessor
from fleet_optimization import FleetOptimizer
from datetime import datetime


def main():
    print("="*60)
    print("COMPLETE PIPELINE EXAMPLE")
    print("="*60)
    
    # 1. Initialize processor
    print("\n1. Initializing data processor...")
    processor = AirlineDataProcessor('delta', 2025)
    
    # 2. Load data
    print("\n2. Loading operational data...")
    df_flights = processor.load_operational_flights_df(max_workers=4)
    print(f"   Loaded {len(df_flights):,} flights")
    
    # 3. Identify hubs
    print("\n3. Identifying hub airports...")
    processor.identify_hubs(df_flights)
    print(f"   Found {len(processor.hubs)} hubs: {processor.hubs}")
    
    # 4. Create optimization problem
    print("\n4. Creating optimization problem...")
    optimizer = FleetOptimizer()
    problem = optimizer.create_problem(
        processor,
        start_date=datetime(2024, 9, 1),
        end_date=datetime(2024, 9, 30)
    )
    print(f"   Problem: {len(problem.flights)} flights, {len(problem.aircraft_types)} aircraft")
    
    # 5. Solve
    print("\n5. Solving with greedy heuristic...")
    solution = optimizer.solve(problem, solver='greedy')
    print(f"   Solution: {len(solution.assignments)} assignments")
    print(f"   Cost: ${solution.objective_value:,.0f}")
    print(f"   Time: {solution.solve_time_seconds:.2f}s")
    
    # 6. Save results
    print("\n6. Saving solution...")
    optimizer.save_solution(solution)
    print(f"   Saved as: {solution.solution_id}")
    
    print("\n✅ Pipeline complete!")


if __name__ == "__main__":
    main()
