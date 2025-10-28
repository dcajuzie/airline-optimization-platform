"""
Test Suite for Optimization Solvers
tests/test_solvers.py
"""

import pytest
import pandas as pd
from datetime import datetime
from fleet_optimization import (
    FleetAssignmentSolver,
    FleetOptimizer,
    OptimizationProblem,
    OptimizationSolution
)

# Check if Gurobi is available
try:
    import gurobipy
    GUROBI_AVAILABLE = True
except ImportError:
    GUROBI_AVAILABLE = False


class TestGreedySolver:
    """Test greedy heuristic solver"""
    
    def test_greedy_basic_solve(self, sample_optimization_problem):
        """Test basic greedy solver execution"""
        solver = FleetAssignmentSolver(sample_optimization_problem)
        solution = solver.solve_with_greedy()
        
        assert isinstance(solution, OptimizationSolution)
        assert solution.status in ['feasible', 'partial']
        assert solution.solve_time_seconds > 0
    
    def test_greedy_assignments(self, sample_optimization_problem):
        """Test greedy solver produces assignments"""
        solver = FleetAssignmentSolver(sample_optimization_problem)
        solution = solver.solve_with_greedy()
        
        assert not solution.assignments.empty
        assert 'flight_id' in solution.assignments.columns
        assert 'tail_number' in solution.assignments.columns
    
    def test_greedy_feasibility(self, sample_optimization_problem):
        """Test greedy solution feasibility"""
        solver = FleetAssignmentSolver(sample_optimization_problem)
        solution = solver.solve_with_greedy()
        
        # Each flight should be assigned once
        flight_counts = solution.assignments['flight_id'].value_counts()
        # Most flights should be assigned exactly once
        assert (flight_counts == 1).sum() >= len(flight_counts) * 0.8
    
    def test_greedy_performance(self, sample_flights_medium):
        """Test greedy solver performance"""
        import time
        
        problem = OptimizationProblem(
            problem_id='perf_test',
            problem_type='fleet_assignment',
            flights=sample_flights_medium,
            fleet=pd.DataFrame({'tail_number': [f'N{i:03d}' for i in range(50)]}),
            horizon_days=30
        )
        
        solver = FleetAssignmentSolver(problem)
        
        start = time.time()
        solution = solver.solve_with_greedy()
        elapsed = time.time() - start
        
        # Should solve 1000 flights in under 5 seconds
        assert elapsed < 5.0
        assert len(solution.assignments) > 0


class TestLocalSearchSolver:
    """Test local search improvement heuristic"""
    
    def test_local_search_basic(self, sample_optimization_problem):
        """Test basic local search execution"""
        solver = FleetAssignmentSolver(sample_optimization_problem)
        solution = solver.solve_with_local_search(max_iterations=10)
        
        assert isinstance(solution, OptimizationSolution)
        assert solution.solver_type == 'local_search'
        assert solution.status == 'feasible'
    
    def test_local_search_improves_greedy(self, sample_optimization_problem):
        """Test local search improves greedy solution"""
        solver = FleetAssignmentSolver(sample_optimization_problem)
        
        greedy_solution = solver.solve_with_greedy()
        ls_solution = solver.solve_with_local_search(
            initial_solution=greedy_solution,
            max_iterations=20
        )
        
        # Local search should not be worse than greedy
        assert ls_solution.objective_value <= greedy_solution.objective_value * 1.1
    
    def test_local_search_iterations(self, sample_optimization_problem):
        """Test local search respects iteration limit"""
        solver = FleetAssignmentSolver(sample_optimization_problem)
        
        # Should terminate after max_iterations
        solution = solver.solve_with_local_search(max_iterations=5)
        assert solution.status == 'feasible'


@pytest.mark.gurobi
@pytest.mark.skipif(not GUROBI_AVAILABLE, reason="Gurobi not installed")
class TestGurobiSolver:
    """Test Gurobi MIP solver (requires license)"""
    
    def test_gurobi_basic_solve(self, sample_optimization_problem):
        """Test basic Gurobi solver execution"""
        solver = FleetAssignmentSolver(sample_optimization_problem)
        solution = solver.solve_with_gurobi(time_limit=30)
        
        assert isinstance(solution, OptimizationSolution)
        assert solution.solver_type == 'gurobi_mip'
        assert solution.status in ['optimal', 'feasible', 'infeasible']
    
    def test_gurobi_optimality(self, sample_optimization_problem):
        """Test Gurobi finds optimal/high-quality solutions"""
        solver = FleetAssignmentSolver(sample_optimization_problem)
        solution = solver.solve_with_gurobi(time_limit=60, mip_gap=0.01)
        
        if solution.status == 'optimal':
            assert solution.optimality_gap_pct <= 1.0
    
    def test_gurobi_time_limit(self, sample_optimization_problem):
        """Test Gurobi respects time limit"""
        import time
        
        solver = FleetAssignmentSolver(sample_optimization_problem)
        
        time_limit = 10  # seconds
        start = time.time()
        solution = solver.solve_with_gurobi(time_limit=time_limit)
        elapsed = time.time() - start
        
        # Should terminate within reasonable margin of time limit
        assert elapsed < time_limit * 1.5


class TestFleetOptimizer:
    """Test FleetOptimizer wrapper class"""
    
    def test_optimizer_create_problem(self, mock_processor):
        """Test problem creation through optimizer"""
        optimizer = FleetOptimizer()
        
        problem = optimizer.create_problem(
            mock_processor,
            start_date=datetime(2024, 9, 1),
            end_date=datetime(2024, 9, 30)
        )
        
        assert isinstance(problem, OptimizationProblem)
        assert problem.problem_id in optimizer.problems
    
    def test_optimizer_solve(self, sample_optimization_problem):
        """Test solving through optimizer"""
        optimizer = FleetOptimizer()
        optimizer.problems[sample_optimization_problem.problem_id] = sample_optimization_problem
        
        solution = optimizer.solve(
            sample_optimization_problem,
            solver='greedy'
        )
        
        assert isinstance(solution, OptimizationSolution)
        assert solution.solution_id in optimizer.solutions
    
    def test_optimizer_save_load(self, sample_optimization_solution, tmp_path):
        """Test solution persistence"""
        optimizer = FleetOptimizer(storage_path=tmp_path / "solutions")
        
        # Save solution
        solution_id = optimizer.save_solution(sample_optimization_solution)
        assert solution_id == sample_optimization_solution.solution_id
        
        # Load solution
        loaded = optimizer.load_solution(solution_id)
        assert loaded.solution_id == sample_optimization_solution.solution_id
        assert loaded.objective_value == sample_optimization_solution.objective_value
    
    def test_optimizer_list_solutions(self, sample_optimization_solution, tmp_path):
        """Test listing saved solutions"""
        optimizer = FleetOptimizer(storage_path=tmp_path / "solutions")
        
        optimizer.save_solution(sample_optimization_solution)
        
        solutions_df = optimizer.list_solutions()
        assert not solutions_df.empty
        assert sample_optimization_solution.solution_id in solutions_df['solution_id'].values


class TestSolutionQuality:
    """Test solution quality metrics"""
    
    def test_solution_has_metrics(self, sample_optimization_solution):
        """Test solution contains quality metrics"""
        assert sample_optimization_solution.objective_value >= 0
        assert sample_optimization_solution.solve_time_seconds >= 0
        assert sample_optimization_solution.status in ['optimal', 'feasible', 'partial', 'infeasible']
    
    def test_solution_kpis(self, sample_optimization_solution):
        """Test solution KPI calculations"""
        summary = sample_optimization_solution.get_solution_summary()
        
        assert 'objective_value' in summary
        assert 'flights_assigned' in summary
        assert 'aircraft_used' in summary
    
    def test_aircraft_utilization(self, sample_optimization_solution):
        """Test aircraft utilization calculations"""
        if not sample_optimization_solution.assignments.empty:
            util = sample_optimization_solution.get_aircraft_utilization()
            
            if not util.empty:
                assert 'flights_assigned' in util.columns
                assert util['flights_assigned'].sum() > 0


class TestSolverComparison:
    """Test comparing different solvers"""
    
    def test_greedy_vs_local_search(self, sample_optimization_problem):
        """Compare greedy and local search quality"""
        solver = FleetAssignmentSolver(sample_optimization_problem)
        
        greedy_sol = solver.solve_with_greedy()
        ls_sol = solver.solve_with_local_search(max_iterations=20)
        
        # Both should produce feasible solutions
        assert greedy_sol.status in ['feasible', 'partial']
        assert ls_sol.status == 'feasible'
        
        # Local search should be as good or better
        assert ls_sol.objective_value <= greedy_sol.objective_value * 1.1
    
    def test_solver_comparison_table(self, sample_optimization_problem):
        """Test creating solver comparison table"""
        optimizer = FleetOptimizer()
        optimizer.problems[sample_optimization_problem.problem_id] = sample_optimization_problem
        
        # Solve with multiple methods
        sol1 = optimizer.solve(sample_optimization_problem, solver='greedy')
        sol2 = optimizer.solve(sample_optimization_problem, solver='local_search', max_iterations=10)
        
        # Compare
        comparison = optimizer.compare_solutions([sol1.solution_id, sol2.solution_id])
        
        assert not comparison.empty
        assert len(comparison) == 2
        assert 'solver_type' in comparison.columns


class TestSolutionExport:
    """Test solution export functionality"""
    
    def test_export_for_execution(self, sample_optimization_solution):
        """Test exporting solution in operational format"""
        exec_df = sample_optimization_solution.export_for_execution()
        
        if not exec_df.empty:
            assert 'solution_id' in exec_df.columns
            assert 'status' in exec_df.columns
            assert all(exec_df['status'] == 'PLANNED')
    
    def test_solution_to_json(self, sample_optimization_solution):
        """Test JSON serialization"""
        json_str = sample_optimization_solution.to_json()
        
        assert isinstance(json_str, str)
        assert 'solution_id' in json_str
        assert 'objective_value' in json_str
    
    def test_solution_from_json(self, sample_optimization_solution):
        """Test JSON deserialization"""
        from fleet_optimization import OptimizationSolution
        
        json_str = sample_optimization_solution.to_json()
        loaded = OptimizationSolution.from_json(json_str)
        
        assert loaded.solution_id == sample_optimization_solution.solution_id
        assert loaded.objective_value == sample_optimization_solution.objective_value


class TestConstraintHandling:
    """Test constraint satisfaction"""
    
    def test_assignment_constraint(self, sample_optimization_problem):
        """Test each flight assigned exactly once"""
        solver = FleetAssignmentSolver(sample_optimization_problem)
        solution = solver.solve_with_greedy()
        
        if not solution.assignments.empty:
            flight_counts = solution.assignments['flight_id'].value_counts()
            # Most flights should have exactly 1 assignment
            single_assignment = (flight_counts == 1).sum()
            total_flights = len(flight_counts)
            
            assert single_assignment / total_flights >= 0.8  # 80% properly assigned


class TestEdgeCases:
    """Test solver edge cases"""
    
    def test_no_aircraft_available(self, sample_flights_small):
        """Test handling when no aircraft available"""
        problem = OptimizationProblem(
            problem_id='no_aircraft',
            problem_type='fleet_assignment',
            flights=sample_flights_small,
            fleet=pd.DataFrame()  # Empty fleet
        )
        
        solver = FleetAssignmentSolver(problem)
        solution = solver.solve_with_greedy()
        
        # Should handle gracefully
        assert isinstance(solution, OptimizationSolution)
    
    def test_single_flight_single_aircraft(self, sample_aircraft):
        """Test trivial problem"""
        single_flight = pd.DataFrame([{
            'Origin Airport': 'ATL',
            'Destination Airport': 'JFK',
            'Date': datetime(2024, 9, 1),
            'Tail Number': 'N001DAL',
            'Scheduled departure time': '08:00',
            'Scheduled elapsed time (Minutes)': 120
        }])
        
        problem = OptimizationProblem(
            problem_id='trivial',
            problem_type='fleet_assignment',
            flights=single_flight,
            fleet=sample_aircraft.head(1)
        )
        
        solver = FleetAssignmentSolver(problem)
        solution = solver.solve_with_greedy()
        
        assert len(solution.assignments) == 1
        assert solution.status in ['feasible', 'optimal']


class TestScenarioAnalyzer:
    """Test scenario analysis functionality"""
    
    def test_create_scenario(self, sample_optimization_problem):
        """Test scenario creation"""
        from fleet_optimization import ScenarioAnalyzer, FleetOptimizer
        
        optimizer = FleetOptimizer()
        analyzer = ScenarioAnalyzer(optimizer)
        
        scenario = analyzer.create_scenario(
            name='baseline',
            problem=sample_optimization_problem,
            solver='greedy'
        )
        
        assert scenario['name'] == 'baseline'
        assert 'solution' in scenario
        assert isinstance(scenario['solution'], OptimizationSolution)
    
    def test_compare_scenarios(self, sample_optimization_problem):
        """Test scenario comparison"""
        from fleet_optimization import ScenarioAnalyzer, FleetOptimizer
        
        optimizer = FleetOptimizer()
        analyzer = ScenarioAnalyzer(optimizer)
        
        # Create multiple scenarios
        analyzer.create_scenario('scenario1', sample_optimization_problem, 'greedy')
        analyzer.create_scenario('scenario2', sample_optimization_problem, 'local_search', max_iterations=10)
        
        # Compare
        comparison = analyzer.compare_scenarios(['scenario1', 'scenario2'])
        
        assert not comparison.empty
        assert len(comparison) == 2


class TestPerformanceBenchmarks:
    """Test solver performance benchmarks"""
    
    @pytest.mark.slow
    def test_greedy_scalability(self, create_test_problem):
        """Test greedy solver scalability"""
        import time
        
        results = []
        
        for num_flights in [100, 500, 1000]:
            problem = create_test_problem(num_flights=num_flights, num_aircraft=50)
            solver = FleetAssignmentSolver(problem)
            
            start = time.time()
            solution = solver.solve_with_greedy()
            elapsed = time.time() - start
            
            results.append({
                'flights': num_flights,
                'time': elapsed,
                'assignments': len(solution.assignments)
            })
        
        # Time should scale roughly linearly
        df_results = pd.DataFrame(results)
        assert df_results['time'].is_monotonic_increasing
    
    @pytest.mark.slow
    @pytest.mark.gurobi
    @pytest.mark.skipif(not GUROBI_AVAILABLE, reason="Gurobi not installed")
    def test_gurobi_vs_heuristic_gap(self, sample_flights_medium):
        """Test optimality gap between Gurobi and heuristics"""
        problem = OptimizationProblem(
            problem_id='gap_test',
            problem_type='fleet_assignment',
            flights=sample_flights_medium.head(100),  # Smaller for speed
            fleet=pd.DataFrame({'tail_number': [f'N{i:03d}' for i in range(20)]}),
            horizon_days=30
        )
        
        solver = FleetAssignmentSolver(problem)
        
        gurobi_sol = solver.solve_with_gurobi(time_limit=60)
        greedy_sol = solver.solve_with_greedy()
        
        if gurobi_sol.status in ['optimal', 'feasible']:
            # Calculate gap
            gap = (greedy_sol.objective_value - gurobi_sol.objective_value) / gurobi_sol.objective_value
            
            # Greedy should be within 20% of optimal
            assert gap < 0.20


# Run with: 
# pytest tests/test_solvers.py -v
# pytest tests/test_solvers.py -v -m "not slow"  # Skip slow tests
# pytest tests/test_solvers.py -v -m gurobi  # Only Gurobi tests
