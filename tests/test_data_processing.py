"""
Test Suite for AirlineDataProcessor
tests/test_data_processing.py
"""

import pytest
import pandas as pd
from datetime import datetime


class TestProcessorInitialization:
    """Test processor initialization"""
    
    def test_create_processor(self, mock_processor):
        """Test basic processor creation"""
        assert mock_processor.airline == 'delta'
        assert mock_processor.planning_year == 2025
    
    def test_aircraft_specs_loaded(self, mock_processor):
        """Test aircraft specs are loaded"""
        assert hasattr(mock_processor, 'aircraft_capacity_map')
        assert len(mock_processor.aircraft_capacity_map) > 0


class TestFlightDataLoading:
    """Test flight data operations"""
    
    def test_load_flights(self, mock_processor):
        """Test flight data loading"""
        assert mock_processor.df_flights is not None
        assert not mock_processor.df_flights.empty
        assert 'Origin Airport' in mock_processor.df_flights.columns
    
    def test_flights_have_required_columns(self, mock_processor):
        """Test required columns present"""
        required = ['Origin Airport', 'Destination Airport', 'Date']
        for col in required:
            assert col in mock_processor.df_flights.columns


class TestHubDetection:
    """Test hub identification"""
    
    def test_hubs_identified(self, mock_processor):
        """Test hub detection"""
        assert mock_processor.hubs is not None
        assert len(mock_processor.hubs) > 0
        assert isinstance(mock_processor.hubs, set)
    
    def test_hub_airports_valid(self, mock_processor):
        """Test hub airports are valid 3-letter codes"""
        for hub in mock_processor.hubs:
            assert len(hub) == 3
            assert hub.isupper()


class TestDataValidation:
    """Test data validation"""
    
    def test_date_parsing(self, mock_processor):
        """Test dates are parsed correctly"""
        df = mock_processor.df_flights
        assert pd.api.types.is_datetime64_any_dtype(df['Date'])
    
    def test_no_null_airports(self, mock_processor):
        """Test airports are not null"""
        df = mock_processor.df_flights
        assert df['Origin Airport'].notna().all()
        assert df['Destination Airport'].notna().all()


class TestAircraftOperations:
    """Test aircraft-related operations"""
    
    def test_aircraft_capacity_map(self, mock_processor):
        """Test aircraft capacity mapping"""
        assert len(mock_processor.aircraft_capacity_map) > 0
        for tail, capacity in mock_processor.aircraft_capacity_map.items():
            assert capacity > 0
            assert capacity < 500  # Reasonable range


# Run with: pytest tests/test_data_processing.py -v
