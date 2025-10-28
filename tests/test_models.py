"""
Test Suite for Advanced Optimization Models
tests/test_models.py
"""

import pytest
import pandas as pd


class TestNetworkDesign:
    """Test network design optimization"""
    
    def test_network_solver_creation(self, sample_optimization_problem):
        """Test network design solver creation"""
        from optimization_models import NetworkDesignSolver
        
        solver = NetworkDesignSolver(sample_optimization_problem)
        assert solver.problem == sample_optimization_problem


class TestRouteProfitability:
    """Test route profitability analysis"""
    
    def test_route_analysis(self, sample_optimization_problem):
        """Test route profitability analysis"""
        from optimization_models import RouteProfitabilityAnalyzer
        
        analyzer = RouteProfitabilityAnalyzer(sample_optimization_problem)
        results = analyzer.analyze_routes()
        
        if not results.empty:
            assert 'route' in results.columns
            assert 'profit' in results.columns


class TestMultiObjective:
    """Test multi-objective optimization"""
    
    def test_multi_objective_solver(self, sample_optimization_problem):
        """Test multi-objective optimization"""
        from optimization_models import MultiObjectiveOptimizer
        
        optimizer = MultiObjectiveOptimizer(sample_optimization_problem)
        assert optimizer.problem == sample_optimization_problem


class TestRollingHorizon:
    """Test rolling horizon optimization"""
    
    def test_rolling_horizon(self, sample_optimization_problem):
        """Test rolling horizon planning"""
        from optimization_models import RollingHorizonOptimizer
        
        planner = RollingHorizonOptimizer(sample_optimization_problem)
        assert planner.problem == sample_optimization_problem
        assert planner.window_size_days > 0


# Run with: pytest tests/test_models.py -v
