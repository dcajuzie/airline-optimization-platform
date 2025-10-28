"""
Export Results Example
examples/07_export_results.py
"""

import sys
from pathlib import Path
import pandas as pd

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root / 'src'))


def main():
    """Demonstrate result export"""
    print("="*60)
    print("EXPORT RESULTS")
    print("="*60)
    
    from fleet_optimization import OptimizationProblem, FleetAssignmentSolver
    
    # Create and solve problem
    flights = pd.DataFrame({
        'Origin Airport': ['ATL']*20,
        'Destination Airport': ['JFK']*20,
        'Date': pd.date_range('2024-09-01', periods=20)
    })
    
    problem = OptimizationProblem(
        problem_id='export_demo',
        problem_type='fleet_assignment',
        flights=flights,
        fleet=pd.DataFrame({'tail_number': ['N001', 'N002', 'N003']})
    )
    
    solver = FleetAssignmentSolver(problem)
    solution = solver.solve_with_greedy()
    
    # Export
    print("\n1. Exporting for operational execution...")
    exec_df = solution.export_for_execution()
    output_path = Path('data/solutions/execution_plan.csv')
    output_path.parent.mkdir(parents=True, exist_ok=True)
    exec_df.to_csv(output_path, index=False)
    print(f"✅ Saved to {output_path}")
    
    # Export JSON
    print("\n2. Exporting to JSON...")
    json_str = solution.to_json()
    json_path = Path('data/solutions/solution.json')
    json_path.write_text(json_str)
    print(f"✅ Saved to {json_path}")
    
    # Export Excel
    print("\n3. Exporting to Excel...")
    from fleet_optimization import export_solution_to_excel
    excel_path = Path('data/solutions/solution.xlsx')
    export_solution_to_excel(solution, excel_path)
    print(f"✅ Saved to {excel_path}")
    
    print("\n" + "="*60)
    print("EXPORT COMPLETE")
    print("="*60)


if __name__ == "__main__":
    main()
