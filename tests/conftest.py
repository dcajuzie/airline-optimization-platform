"""
Pytest Configuration and Shared Fixtures
tests/conftest.py

Provides common test fixtures used across all test modules
"""

import pytest
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from pathlib import Path
import sys

# Add src to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root / 'src'))


# ============================================================================
# SAMPLE DATA FIXTURES
# ============================================================================

@pytest.fixture
def sample_flights_small():
    """Small flight dataset for quick tests (100 flights)"""
    dates = pd.date_range('2024-09-01', periods=100)
    
    routes = [
        ('ATL', 'JFK'), ('ATL', 'LAX'), ('ATL', 'ORD'),
        ('JFK', 'ATL'), ('JFK', 'LAX'), ('LAX', 'ATL'),
        ('LAX', 'ORD'), ('ORD', 'ATL'), ('ORD', 'JFK')
    ]
    
    data = []
    for i, date in enumerate(dates):
        origin, dest = routes[i % len(routes)]
        data.append({
            'Origin Airport': origin,
            'Destination Airport': dest,
            'Date': date,
            'Flight Number': f'DL{1000+i}',
            'Tail Number': f'N{100+(i%20):03d}DAL',
            'Scheduled departure time': f'{6 + (i%16):02d}:00',
            'Scheduled elapsed time (Minutes)': 90 + (i % 60),
            'Aircraft Type': 'Boeing 737-800' if i % 3 == 0 else 'Airbus A320',
            'Departure delay (Minutes)': max(0, np.random.normal(15, 20)),
        })
    
    return pd.DataFrame(data)


@pytest.fixture
def sample_flights_medium():
    """Medium flight dataset (1000 flights)"""
    dates = pd.date_range('2024-09-01', periods=30)
    
    airports = ['ATL', 'JFK', 'LAX', 'ORD', 'DFW', 'DEN', 'SFO', 'SEA']
    aircraft_types = ['Boeing 737-800', 'Airbus A320', 'Boeing 757-200']
    
    data = []
    for i in range(1000):
        date = dates[i % len(dates)]
        origin = np.random.choice(airports)
        dest = np.random.choice([a for a in airports if a != origin])
        
        data.append({
            'Origin Airport': origin,
            'Destination Airport': dest,
            'Date': date,
            'Flight Number': f'DL{1000+i}',
            'Tail Number': f'N{100+(i%50):03d}DAL',
            'Scheduled departure time': f'{6 + (i%16):02d}:00',
            'Scheduled elapsed time (Minutes)': 90 + np.random.randint(-30, 60),
            'Aircraft Type': np.random.choice(aircraft_types),
            'Departure delay (Minutes)': max(0, np.random.normal(15, 20)),
        })
    
    return pd.DataFrame(data)


@pytest.fixture
def sample_aircraft():
    """Sample aircraft specifications"""
    return pd.DataFrame({
        'Registration': [f'N{i:03d}DAL' for i in range(100, 120)],
        'Aircraft Type': ['Boeing 737-800'] * 10 + ['Airbus A320'] * 10,
        'Configuration': ['Y162'] * 10 + ['Y150'] * 10,
        'SeatingCapacity': [162] * 10 + [150] * 10,
        'NormalizedType': ['Boeing 737-800'] * 10 + ['Airbus A320'] * 10,
        'FuelBurn_kg_per_hr': [2600] * 10 + [2500] * 10,
        'A_Check_FH': [600] * 20,
        'C_Check_FH': [6000] * 20,
    })


@pytest.fixture
def sample_hubs():
    """Sample hub airports"""
    return {'ATL', 'JFK', 'LAX', 'ORD'}


@pytest.fixture
def sample_fleet():
    """Sample fleet availability data"""
    return pd.DataFrame({
        'TailNumber': [f'N{i:03d}DAL' for i in range(100, 120)],
        'BaseAirport': ['ATL'] * 10 + ['JFK'] * 5 + ['LAX'] * 5,
        'ServiceStatus': ['In Service'] * 18 + ['Maintenance'] * 2,
    })


# ============================================================================
# OPTIMIZATION PROBLEM FIXTURES
# ============================================================================

@pytest.fixture
def sample_optimization_problem(sample_flights_small, sample_aircraft):
    """Create sample optimization problem"""
    from fleet_optimization import OptimizationProblem
    
    return OptimizationProblem(
        problem_id='test_problem_001',
        problem_type='fleet_assignment',
        flights=sample_flights_small,
        fleet=sample_aircraft,
        horizon_days=30,
        start_date=datetime(2024, 9, 1),
        end_date=datetime(2024, 9, 30)
    )


@pytest.fixture
def sample_optimization_solution(sample_optimization_problem):
    """Create sample optimization solution"""
    from fleet_optimization import OptimizationSolution
    
    # Create mock assignments
    assignments = []
    for idx, flight in sample_optimization_problem.flights.head(50).iterrows():
        assignments.append({
            'flight_id': idx,
            'origin': flight['Origin Airport'],
            'destination': flight['Destination Airport'],
            'tail_number': flight['Tail Number'],
            'date': flight['Date'],
            'cost': 10000
        })
    
    return OptimizationSolution(
        solution_id='test_solution_001',
        problem_id=sample_optimization_problem.problem_id,
        solver_type='test_solver',
        assignments=pd.DataFrame(assignments),
        objective_value=500000,
        solve_time_seconds=1.5,
        status='optimal'
    )


# ============================================================================
# PROCESSOR FIXTURES
# ============================================================================

@pytest.fixture
def mock_processor(sample_flights_small, sample_aircraft, sample_hubs):
    """Create mock processor for testing"""
    class MockProcessor:
        def __init__(self):
            self.airline = 'delta'
            self.planning_year = 2025
            self.df_flights = sample_flights_small
            self.hubs = sample_hubs
            self.aircraft_capacity_map = dict(zip(
                sample_aircraft['Registration'],
                sample_aircraft['SeatingCapacity']
            ))
    
    return MockProcessor()


# ============================================================================
# FILE SYSTEM FIXTURES
# ============================================================================

@pytest.fixture
def temp_data_dir(tmp_path):
    """Create temporary data directory structure"""
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    
    (data_dir / "raw").mkdir()
    (data_dir / "processed").mkdir()
    (data_dir / "solutions").mkdir()
    (data_dir / "cache").mkdir()
    
    return data_dir


@pytest.fixture
def sample_csv_file(tmp_path, sample_flights_small):
    """Create sample CSV file"""
    csv_path = tmp_path / "test_flights.csv"
    sample_flights_small.to_csv(csv_path, index=False)
    return csv_path


# ============================================================================
# NETWORK FIXTURES
# ============================================================================

@pytest.fixture
def sample_network_graph():
    """Create sample NetworkX graph"""
    import networkx as nx
    
    G = nx.DiGraph()
    edges = [
        ('ATL', 'JFK', 50),
        ('ATL', 'LAX', 45),
        ('JFK', 'ATL', 48),
        ('JFK', 'LAX', 30),
        ('LAX', 'ATL', 42),
    ]
    
    for origin, dest, weight in edges:
        G.add_edge(origin, dest, weight=weight, flights=weight)
    
    return G


# ============================================================================
# TEST MARKERS
# ============================================================================

def pytest_configure(config):
    """Register custom markers"""
    config.addinivalue_line(
        "markers", "slow: marks tests as slow (deselect with '-m \"not slow\"')"
    )
    config.addinivalue_line(
        "markers", "integration: marks tests as integration tests"
    )
    config.addinivalue_line(
        "markers", "gurobi: marks tests that require Gurobi license"
    )
    config.addinivalue_line(
        "markers", "network: marks network-related tests"
    )


# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

@pytest.fixture
def assert_dataframe_equal():
    """Helper function to compare DataFrames"""
    def _assert_equal(df1, df2, check_dtype=False):
        pd.testing.assert_frame_equal(df1, df2, check_dtype=check_dtype)
    return _assert_equal


@pytest.fixture
def create_test_problem():
    """Helper function to create test optimization problems"""
    def _create(num_flights=10, num_aircraft=5):
        from fleet_optimization import OptimizationProblem
        
        flights_data = []
        for i in range(num_flights):
            flights_data.append({
                'Origin Airport': 'ATL' if i % 2 == 0 else 'JFK',
                'Destination Airport': 'JFK' if i % 2 == 0 else 'ATL',
                'Date': datetime(2024, 9, 1) + timedelta(days=i % 30),
                'Tail Number': f'N{i % num_aircraft:03d}DAL'
            })
        
        aircraft_data = []
        for i in range(num_aircraft):
            aircraft_data.append({
                'tail_number': f'N{i:03d}DAL',
                'seating_capacity': 150,
                'aircraft_type': 'Boeing 737-800'
            })
        
        return OptimizationProblem(
            problem_id=f'test_{num_flights}_{num_aircraft}',
            problem_type='fleet_assignment',
            flights=pd.DataFrame(flights_data),
            fleet=pd.DataFrame(aircraft_data),
            horizon_days=30,
            start_date=datetime(2024, 9, 1),
            end_date=datetime(2024, 9, 30)
        )
    
    return _create


# ============================================================================
# CLEANUP
# ============================================================================

@pytest.fixture(autouse=True)
def cleanup_test_files():
    """Automatically cleanup test files after each test"""
    yield
    # Cleanup code here if needed
    pass
