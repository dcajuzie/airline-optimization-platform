"""
Integration Tests - End-to-End Workflows
tests/test_integration.py
"""

import pytest
import pandas as pd
from datetime import datetime


@pytest.mark.integration
class TestCompleteWorkflow:
    """Test complete optimization workflow"""
    
    def test_data_to_solution_workflow(self, mock_processor, tmp_path):
        """Test full pipeline from data to solution"""
        from fleet_optimization import FleetOptimizer, OptimizationProblem
        
        # Create problem from processor
        problem = OptimizationProblem(
            problem_id='integration_test',
            problem_type='fleet_assignment',
            flights=mock_processor.df_flights,
            fleet=pd.DataFrame({'tail_number': ['N001', 'N002', 'N003']}),
            horizon_days=30
        )
        
        # Solve
        optimizer = FleetOptimizer(storage_path=tmp_path)
        solution = optimizer.solve(problem, solver='greedy')
        
        # Save
        saved_id = optimizer.save_solution(solution)
        
        # Load
        loaded = optimizer.load_solution(saved_id)
        
        assert loaded.solution_id == solution.solution_id
        assert loaded.objective_value == solution.objective_value


@pytest.mark.integration
class TestDataPipelineIntegration:
    """Test data pipeline integration"""
    
    def test_flights_to_problem(self, sample_flights_small, sample_aircraft):
        """Test converting flights to problem"""
        from fleet_optimization import OptimizationProblem
        
        problem = OptimizationProblem(
            problem_id='pipeline_test',
            problem_type='fleet_assignment',
            flights=sample_flights_small,
            fleet=sample_aircraft
        )
        
        assert len(problem.flight_ids) == len(sample_flights_small)
        assert len(problem.routes) > 0


@pytest.mark.integration
class TestSolutionPersistence:
    """Test solution save/load"""
    
    def test_save_and_load_solution(self, sample_optimization_solution, tmp_path):
        """Test solution persistence"""
        from fleet_optimization import FleetOptimizer
        
        optimizer = FleetOptimizer(storage_path=tmp_path)
        
        # Save
        solution_id = optimizer.save_solution(sample_optimization_solution)
        
        # Load
        loaded = optimizer.load_solution(solution_id)
        
        assert loaded.solution_id == sample_optimization_solution.solution_id
        assert len(loaded.assignments) == len(sample_optimization_solution.assignments)


# Run with: pytest tests/test_integration.py -v -m integration
