"""
Heuristic Solver Comparison
examples/03_heuristic_comparison.py

Compare different solving methods: Greedy vs Local Search vs Gurobi (if available)
"""

import sys
from pathlib import Path
import pandas as pd
import time
from datetime import datetime

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root / 'src'))

from fleet_optimization import OptimizationProblem, FleetAssignmentSolver, FleetOptimizer

# Check Gurobi availability
try:
    import gurobipy
    GUROBI_AVAILABLE = True
except ImportError:
    GUROBI_AVAILABLE = False


def create_test_problem(size='medium'):
    """Create test problem of different sizes"""
    if size == 'small':
        num_flights, num_aircraft = 50, 10
    elif size == 'medium':
        num_flights, num_aircraft = 200, 30
    else:  # large
        num_flights, num_aircraft = 1000, 50
    
    dates = pd.date_range('2024-09-01', periods=30)
    airports = ['ATL', 'JFK', 'LAX', 'ORD', 'DFW', 'DEN']
    
    flights_data = []
    for i in range(num_flights):
        import random
        origin = random.choice(airports)
        dest = random.choice([a for a in airports if a != origin])
        
        flights_data.append({
            'Origin Airport': origin,
            'Destination Airport': dest,
            'Date': dates[i % len(dates)],
            'Flight Number': f'DL{1000+i}',
            'Tail Number': f'N{100+(i%num_aircraft):03d}DAL',
            'Scheduled departure time': f'{6+(i%16):02d}:00',
            'Scheduled elapsed time (Minutes)': 90 + (i % 120),
            'Aircraft Type': 'Boeing 737-800'
        })
    
    fleet_data = [{'tail_number': f'N{100+i:03d}DAL', 'seating_capacity': 162} 
                  for i in range(num_aircraft)]
    
    problem = OptimizationProblem(
        problem_id=f'comparison_{size}',
        problem_type='fleet_assignment',
        flights=pd.DataFrame(flights_data),
        fleet=pd.DataFrame(fleet_data),
        horizon_days=30
    )
    
    return problem


def compare_solvers(problem):
    """Compare all available solvers on the same problem"""
    print(f"\n{'='*70}")
    print(f"COMPARING SOLVERS ON PROBLEM: {problem.problem_id}")
    print(f"Flights: {len(problem.flight_ids)}, Aircraft: {len(problem.aircraft_types)}")
    print(f"{'='*70}")
    
    solver = FleetAssignmentSolver(problem)
    results = []
    
    # 1. Greedy Heuristic
    print("\n1️⃣  Testing Greedy Heuristic...")
    start = time.time()
    greedy_sol = solver.solve_with_greedy()
    greedy_time = time.time() - start
    
    results.append({
        'Method': 'Greedy',
        'Time (s)': greedy_time,
        'Objective': greedy_sol.objective_value,
        'Flights Assigned': len(greedy_sol.assignments),
        'Aircraft Used': greedy_sol.assignments['tail_number'].nunique() if not greedy_sol.assignments.empty else 0,
        'Status': greedy_sol.status,
        'Gap vs Best': 0  # Will calculate later
    })
    print(f"   ✓ Time: {greedy_time:.2f}s | Cost: ${greedy_sol.objective_value:,.0f}")
    
    # 2. Local Search
    print("\n2️⃣  Testing Local Search...")
    start = time.time()
    ls_sol = solver.solve_with_local_search(initial_solution=greedy_sol, max_iterations=50)
    ls_time = time.time() - start
    
    results.append({
        'Method': 'Local Search',
        'Time (s)': ls_time,
        'Objective': ls_sol.objective_value,
        'Flights Assigned': len(ls_sol.assignments),
        'Aircraft Used': ls_sol.assignments['tail_number'].nunique() if not ls_sol.assignments.empty else 0,
        'Status': ls_sol.status,
        'Gap vs Best': 0
    })
    print(f"   ✓ Time: {ls_time:.2f}s | Cost: ${ls_sol.objective_value:,.0f}")
    
    # 3. Gurobi (if available)
    if GUROBI_AVAILABLE:
        print("\n3️⃣  Testing Gurobi MIP...")
        start = time.time()
        try:
            gurobi_sol = solver.solve_with_gurobi(time_limit=60, mip_gap=0.01)
            gurobi_time = time.time() - start
            
            results.append({
                'Method': 'Gurobi MIP',
                'Time (s)': gurobi_time,
                'Objective': gurobi_sol.objective_value,
                'Flights Assigned': len(gurobi_sol.assignments),
                'Aircraft Used': gurobi_sol.assignments['tail_number'].nunique() if not gurobi_sol.assignments.empty else 0,
                'Status': gurobi_sol.status,
                'Gap vs Best': 0
            })
            print(f"   ✓ Time: {gurobi_time:.2f}s | Cost: ${gurobi_sol.objective_value:,.0f}")
        except Exception as e:
            print(f"   ✗ Gurobi failed: {e}")
    else:
        print("\n3️⃣  Gurobi Not Available (install: pip install gurobipy)")
    
    # Calculate gaps
    df_results = pd.DataFrame(results)
    best_objective = df_results['Objective'].min()
    df_results['Gap vs Best'] = ((df_results['Objective'] - best_objective) / best_objective * 100).round(2)
    
    return df_results


def print_comparison_table(df_results):
    """Print nicely formatted comparison table"""
    print(f"\n{'='*90}")
    print("COMPARISON RESULTS")
    print(f"{'='*90}")
    print(f"{'Method':<15} {'Time (s)':<10} {'Cost':<15} {'Flights':<10} {'Aircraft':<10} {'Gap %':<10}")
    print(f"{'-'*90}")
    
    for _, row in df_results.iterrows():
        print(f"{row['Method']:<15} {row['Time (s)']:<10.2f} "
              f"${row['Objective']:<14,.0f} {row['Flights Assigned']:<10} "
              f"{row['Aircraft Used']:<10} {row['Gap vs Best']:<10.2f}%")
    
    print(f"{'='*90}")
    
    # Winner analysis
    best_quality = df_results.loc[df_results['Objective'].idxmin()]
    fastest = df_results.loc[df_results['Time (s)'].idxmin()]
    
    print(f"\n🏆 Best Quality: {best_quality['Method']} (${best_quality['Objective']:,.0f})")
    print(f"⚡ Fastest: {fastest['Method']} ({fastest['Time (s)']:.2f}s)")
    
    # Speed vs Quality tradeoff
    df_results['Efficiency'] = df_results['Time (s)'] * (1 + df_results['Gap vs Best']/100)
    best_tradeoff = df_results.loc[df_results['Efficiency'].idxmin()]
    print(f"⚖️  Best Tradeoff: {best_tradeoff['Method']}")


def scalability_test():
    """Test solver scalability across problem sizes"""
    print(f"\n{'='*70}")
    print("SCALABILITY ANALYSIS")
    print(f"{'='*70}")
    
    sizes = ['small', 'medium', 'large']
    all_results = []
    
    for size in sizes:
        print(f"\n📊 Testing {size.upper()} problem...")
        problem = create_test_problem(size)
        df_results = compare_solvers(problem)
        
        for _, row in df_results.iterrows():
            all_results.append({
                'Problem Size': size,
                'Flights': len(problem.flight_ids),
                'Method': row['Method'],
                'Time (s)': row['Time (s)'],
                'Gap %': row['Gap vs Best']
            })
    
    df_scalability = pd.DataFrame(all_results)
    
    print(f"\n{'='*70}")
    print("SCALABILITY SUMMARY")
    print(f"{'='*70}")
    
    for method in df_scalability['Method'].unique():
        method_data = df_scalability[df_scalability['Method'] == method]
        print(f"\n{method}:")
        for _, row in method_data.iterrows():
            print(f"  {row['Problem Size']:8} ({row['Flights']:4} flights): "
                  f"{row['Time (s)']:6.2f}s | Gap: {row['Gap %']:5.2f}%")


def main():
    print("\n" + "="*70)
    print("HEURISTIC SOLVER COMPARISON")
    print("="*70)
    print("\nComparing Greedy, Local Search, and Gurobi MIP (if available)")
    
    # Test 1: Medium problem comparison
    problem = create_test_problem('medium')
    df_results = compare_solvers(problem)
    print_comparison_table(df_results)
    
    # Test 2: Scalability
    print("\n" + "="*70)
    scalability_test()
    
    print("\n" + "="*70)
    print("✅ COMPARISON COMPLETE")
    print("="*70)
    print("\n💡 Key Takeaways:")
    print("  • Greedy: Fast, 5-10% from optimal")
    print("  • Local Search: Better quality, moderate time")
    print("  • Gurobi: Best quality, longer time (needs license)")


if __name__ == "__main__":
    main()
