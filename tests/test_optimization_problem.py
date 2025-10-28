"""
Test Suite for OptimizationProblem Class
tests/test_optimization_problem.py
"""

import pytest
import pandas as pd
from datetime import datetime, timedelta
from fleet_optimization import OptimizationProblem


class TestOptimizationProblemCreation:
    """Test problem creation and initialization"""
    
    def test_create_basic_problem(self, sample_flights_small, sample_aircraft):
        """Test basic problem creation"""
        problem = OptimizationProblem(
            problem_id='test_001',
            problem_type='fleet_assignment',
            flights=sample_flights_small,
            fleet=sample_aircraft,
            horizon_days=30
        )
        
        assert problem.problem_id == 'test_001'
        assert problem.problem_type == 'fleet_assignment'
        assert len(problem.flights) == len(sample_flights_small)
        assert len(problem.fleet) == len(sample_aircraft)
    
    def test_problem_with_dates(self, sample_flights_small, sample_aircraft):
        """Test problem with explicit date range"""
        start = datetime(2024, 9, 1)
        end = datetime(2024, 9, 30)
        
        problem = OptimizationProblem(
            problem_id='test_002',
            problem_type='fleet_assignment',
            flights=sample_flights_small,
            fleet=sample_aircraft,
            start_date=start,
            end_date=end
        )
        
        assert problem.start_date == start
        assert problem.end_date == end
        assert problem.horizon_days == 29
    
    def test_automatic_end_date(self, sample_flights_small, sample_aircraft):
        """Test automatic end date calculation"""
        start = datetime(2024, 9, 1)
        horizon = 30
        
        problem = OptimizationProblem(
            problem_id='test_003',
            problem_type='fleet_assignment',
            flights=sample_flights_small,
            fleet=sample_aircraft,
            start_date=start,
            horizon_days=horizon
        )
        
        expected_end = start + timedelta(days=horizon)
        assert problem.end_date == expected_end


class TestProblemValidation:
    """Test problem validation logic"""
    
    def test_empty_flights_fails(self, sample_aircraft):
        """Test that empty flights raises error"""
        with pytest.raises(ValueError, match="No flight data provided"):
            OptimizationProblem(
                problem_id='test_empty',
                problem_type='fleet_assignment',
                flights=pd.DataFrame(),
                fleet=sample_aircraft
            )
    
    def test_missing_required_columns(self, sample_aircraft):
        """Test validation catches missing required columns"""
        bad_flights = pd.DataFrame({
            'Flight Number': ['DL100', 'DL200'],
            # Missing Origin and Destination columns
        })
        
        with pytest.raises(ValueError, match="Missing required flight columns"):
            OptimizationProblem(
                problem_id='test_bad',
                problem_type='fleet_assignment',
                flights=bad_flights,
                fleet=sample_aircraft
            )
    
    def test_invalid_date_range(self, sample_flights_small, sample_aircraft):
        """Test validation catches invalid date range"""
        with pytest.raises(ValueError, match="Invalid date range"):
            OptimizationProblem(
                problem_id='test_dates',
                problem_type='fleet_assignment',
                flights=sample_flights_small,
                fleet=sample_aircraft,
                start_date=datetime(2024, 9, 30),
                end_date=datetime(2024, 9, 1)  # End before start
            )


class TestDerivedStructures:
    """Test computed problem attributes"""
    
    def test_flight_ids_extracted(self, sample_optimization_problem):
        """Test flight IDs are extracted correctly"""
        assert len(sample_optimization_problem.flight_ids) > 0
        assert all(isinstance(fid, (int, str)) for fid in sample_optimization_problem.flight_ids)
    
    def test_routes_identified(self, sample_optimization_problem):
        """Test routes are identified correctly"""
        assert len(sample_optimization_problem.routes) > 0
        
        # Each route should be "ORIGIN-DEST" format
        for route in sample_optimization_problem.routes:
            assert '-' in route
            origin, dest = route.split('-')
            assert len(origin) == 3
            assert len(dest) == 3
    
    def test_airports_extracted(self, sample_optimization_problem):
        """Test airports are extracted from routes"""
        assert len(sample_optimization_problem.airports) > 0
        
        # Should have at least the airports in the flights
        flights = sample_optimization_problem.flights
        expected_airports = set(
            list(flights['Origin Airport'].unique()) +
            list(flights['Destination Airport'].unique())
        )
        
        assert set(sample_optimization_problem.airports) == expected_airports
    
    def test_aircraft_types_extracted(self, sample_optimization_problem):
        """Test aircraft types are extracted correctly"""
        assert len(sample_optimization_problem.aircraft_types) > 0


class TestProblemMethods:
    """Test problem utility methods"""
    
    def test_get_flight_route(self, sample_optimization_problem):
        """Test getting route for a flight"""
        flight_id = sample_optimization_problem.flight_ids[0]
        route = sample_optimization_problem.get_flight_route(flight_id)
        
        assert isinstance(route, str)
        assert '-' in route
    
    def test_get_problem_summary(self, sample_optimization_problem):
        """Test problem summary generation"""
        summary = sample_optimization_problem.get_problem_summary()
        
        assert 'problem_id' in summary
        assert 'flights' in summary
        assert 'aircraft' in summary
        assert 'routes' in summary
        assert 'airports' in summary
        
        assert summary['flights'] > 0
        assert summary['routes'] > 0


class TestObjectiveWeights:
    """Test objective weight handling"""
    
    def test_default_weights(self, sample_flights_small, sample_aircraft):
        """Test default objective weights"""
        problem = OptimizationProblem(
            problem_id='test_weights',
            problem_type='fleet_assignment',
            flights=sample_flights_small,
            fleet=sample_aircraft
        )
        
        weights = problem.objective_weights
        assert 'cost' in weights
        assert 'revenue' in weights
        assert 'utilization' in weights
        
        # Weights should sum to 1.0 (approximately)
        assert abs(sum(weights.values()) - 1.0) < 0.01
    
    def test_custom_weights(self, sample_flights_small, sample_aircraft):
        """Test custom objective weights"""
        custom_weights = {
            'cost': 0.8,
            'revenue': 0.1,
            'utilization': 0.1
        }
        
        problem = OptimizationProblem(
            problem_id='test_custom',
            problem_type='fleet_assignment',
            flights=sample_flights_small,
            fleet=sample_aircraft,
            objective_weights=custom_weights
        )
        
        assert problem.objective_weights == custom_weights


class TestConstraints:
    """Test constraint handling"""
    
    def test_default_constraints(self, sample_optimization_problem):
        """Test default constraints dict"""
        assert isinstance(sample_optimization_problem.constraints, dict)
    
    def test_custom_constraints(self, sample_flights_small, sample_aircraft):
        """Test custom constraints"""
        constraints = {
            'min_turnaround': 45,
            'max_duty_hours': 14,
            'maintenance_required': True
        }
        
        problem = OptimizationProblem(
            problem_id='test_constraints',
            problem_type='fleet_assignment',
            flights=sample_flights_small,
            fleet=sample_aircraft,
            constraints=constraints
        )
        
        assert problem.constraints == constraints


class TestProblemTypes:
    """Test different problem types"""
    
    @pytest.mark.parametrize('problem_type', [
        'fleet_assignment',
        'network_design',
        'crew_scheduling'
    ])
    def test_problem_types(self, sample_flights_small, sample_aircraft, problem_type):
        """Test different problem types are accepted"""
        problem = OptimizationProblem(
            problem_id=f'test_{problem_type}',
            problem_type=problem_type,
            flights=sample_flights_small,
            fleet=sample_aircraft
        )
        
        assert problem.problem_type == problem_type


class TestProblemSerialization:
    """Test problem serialization (if implemented)"""
    
    def test_problem_to_dict(self, sample_optimization_problem):
        """Test converting problem to dict"""
        summary = sample_optimization_problem.get_problem_summary()
        
        assert isinstance(summary, dict)
        assert 'problem_id' in summary
        assert 'created_at' in summary


class TestEdgeCases:
    """Test edge cases and boundary conditions"""
    
    def test_single_flight(self, sample_aircraft):
        """Test problem with single flight"""
        single_flight = pd.DataFrame([{
            'Origin Airport': 'ATL',
            'Destination Airport': 'JFK',
            'Date': datetime(2024, 9, 1),
            'Tail Number': 'N001DAL'
        }])
        
        problem = OptimizationProblem(
            problem_id='test_single',
            problem_type='fleet_assignment',
            flights=single_flight,
            fleet=sample_aircraft
        )
        
        assert len(problem.flight_ids) == 1
        assert len(problem.routes) == 1
    
    def test_single_aircraft(self, sample_flights_small):
        """Test problem with single aircraft"""
        single_aircraft = pd.DataFrame([{
            'tail_number': 'N001DAL',
            'seating_capacity': 150,
            'aircraft_type': 'Boeing 737-800'
        }])
        
        problem = OptimizationProblem(
            problem_id='test_single_ac',
            problem_type='fleet_assignment',
            flights=sample_flights_small,
            fleet=single_aircraft
        )
        
        assert len(problem.aircraft_types) == 1
    
    def test_empty_fleet_warning(self, sample_flights_small):
        """Test handling of empty fleet data"""
        # Should create problem with warning but not fail
        problem = OptimizationProblem(
            problem_id='test_no_fleet',
            problem_type='fleet_assignment',
            flights=sample_flights_small,
            fleet=pd.DataFrame()
        )
        
        assert problem.problem_id == 'test_no_fleet'


# Run with: pytest tests/test_optimization_problem.py -v
