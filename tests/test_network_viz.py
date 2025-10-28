"""
Test Suite for Network Visualization
tests/test_network_viz.py
"""

import pytest
import pandas as pd
import networkx as nx
import plotly.graph_objects as go
from datetime import datetime, timedelta


# Sample test data
@pytest.fixture
def sample_flight_data():
    """Create sample flight data for testing"""
    dates = pd.date_range('2024-09-01', periods=100)
    
    data = []
    routes = [
        ('ATL', 'JFK', 50),
        ('ATL', 'LAX', 45),
        ('ATL', 'ORD', 40),
        ('JFK', 'ATL', 48),
        ('JFK', 'LAX', 30),
        ('LAX', 'ATL', 42),
        ('LAX', 'ORD', 25),
        ('ORD', 'ATL', 38),
        ('ORD', 'JFK', 28),
    ]
    
    for origin, dest, count in routes:
        for i in range(count):
            data.append({
                'Origin Airport': origin,
                'Destination Airport': dest,
                'Date': dates[i % len(dates)],
                'Flight Number': f'DL{i+1000}',
                'Tail Number': f'N{i+100}DAL'
            })
    
    return pd.DataFrame(data)


@pytest.fixture
def sample_hubs():
    """Sample hub airports"""
    return {'ATL', 'JFK', 'LAX', 'ORD'}


class TestNetworkBuilder:
    """Test network graph construction"""
    
    def test_build_basic_graph(self, sample_flight_data):
        """Test basic graph construction"""
        from network_viz import NetworkVisualizer
        
        viz = NetworkVisualizer(sample_flight_data)
        G = viz.build_network_graph()
        
        assert isinstance(G, nx.DiGraph)
        assert G.number_of_nodes() > 0
        assert G.number_of_edges() > 0
    
    def test_filter_by_origin(self, sample_flight_data):
        """Test filtering by origin airport"""
        from network_viz import NetworkVisualizer
        
        viz = NetworkVisualizer(sample_flight_data)
        G = viz.build_network_graph(origin_filter='ATL')
        
        # All edges should originate from ATL
        for edge in G.edges():
            assert edge[0] == 'ATL'
    
    def test_hub_only_network(self, sample_flight_data, sample_hubs):
        """Test hub-to-hub network construction"""
        from network_viz import NetworkVisualizer
        
        viz = NetworkVisualizer(sample_flight_data, hubs=sample_hubs)
        G = viz.build_network_graph(hub_only=True)
        
        # All nodes should be hubs
        for node in G.nodes():
            assert node in sample_hubs
    
    def test_edge_weights(self, sample_flight_data):
        """Test edge weights represent flight counts"""
        from network_viz import NetworkVisualizer
        
        viz = NetworkVisualizer(sample_flight_data)
        G = viz.build_network_graph()
        
        # Check ATL-JFK edge weight
        if G.has_edge('ATL', 'JFK'):
            weight = G['ATL']['JFK']['weight']
            expected = len(sample_flight_data[
                (sample_flight_data['Origin Airport'] == 'ATL') &
                (sample_flight_data['Destination Airport'] == 'JFK')
            ])
            assert weight == expected
    
    def test_no_self_loops(self, sample_flight_data):
        """Test that self-loops are excluded"""
        from network_viz import NetworkVisualizer
        
        viz = NetworkVisualizer(sample_flight_data)
        G = viz.build_network_graph()
        
        # Check no self-loops
        for edge in G.edges():
            assert edge[0] != edge[1]


class TestPlotlyVisualization:
    """Test Plotly figure generation"""
    
    def test_create_basic_figure(self, sample_flight_data, sample_hubs):
        """Test basic Plotly figure creation"""
        from network_viz import NetworkVisualizer
        
        viz = NetworkVisualizer(sample_flight_data, hubs=sample_hubs)
        fig = viz.create_plotly_network(
            origin='ATL',
            destinations=['JFK', 'LAX', 'ORD']
        )
        
        assert isinstance(fig, go.Figure)
        assert len(fig.data) > 0
    
    def test_figure_has_title(self, sample_flight_data, sample_hubs):
        """Test figure has proper title (no deprecated syntax)"""
        from network_viz import NetworkVisualizer
        
        viz = NetworkVisualizer(sample_flight_data, hubs=sample_hubs)
        fig = viz.create_plotly_network(
            origin='ATL',
            destinations=['JFK', 'LAX'],
            title="Test Network"
        )
        
        # Check title is properly formatted
        assert 'title' in fig.layout
        assert 'text' in fig.layout.title
        assert fig.layout.title.text == "Test Network"
    
    def test_empty_network_handling(self, sample_flight_data):
        """Test handling of empty network"""
        from network_viz import NetworkVisualizer
        
        viz = NetworkVisualizer(sample_flight_data)
        fig = viz.create_plotly_network(
            origin='ATL',
            destinations=['XXX', 'YYY']  # Non-existent airports
        )
        
        # Should return figure with error message
        assert isinstance(fig, go.Figure)
    
    def test_hub_network_visualization(self, sample_flight_data, sample_hubs):
        """Test hub network visualization"""
        from network_viz import NetworkVisualizer
        
        viz = NetworkVisualizer(sample_flight_data, hubs=sample_hubs)
        fig = viz.create_hub_network(selected_hub='ATL')
        
        assert isinstance(fig, go.Figure)
        assert len(fig.data) > 0
    
    def test_node_coloring(self, sample_flight_data, sample_hubs):
        """Test that nodes are colored correctly"""
        from network_viz import NetworkVisualizer
        
        viz = NetworkVisualizer(sample_flight_data, hubs=sample_hubs)
        fig = viz.create_plotly_network(
            origin='ATL',
            destinations=['JFK', 'LAX', 'BOS']  # BOS not a hub
        )
        
        # Find node trace
        node_trace = None
        for trace in fig.data:
            if trace.mode and 'markers' in trace.mode:
                node_trace = trace
                break
        
        assert node_trace is not None
        # ATL (origin) should be red, hubs orange, others lightblue
        colors = node_trace.marker.color
        assert 'red' in colors or any(c == 'red' for c in colors)


class TestNetworkStatistics:
    """Test network statistics calculation"""
    
    def test_get_network_stats(self, sample_flight_data):
        """Test network statistics"""
        from network_viz import NetworkVisualizer
        
        viz = NetworkVisualizer(sample_flight_data)
        viz.build_network_graph()
        stats = viz.get_network_stats()
        
        assert 'nodes' in stats
        assert 'edges' in stats
        assert 'density' in stats
        assert 'avg_degree' in stats
        
        assert stats['nodes'] > 0
        assert stats['edges'] > 0
        assert 0 <= stats['density'] <= 1
    
    def test_connectivity(self, sample_flight_data):
        """Test network connectivity check"""
        from network_viz import NetworkVisualizer
        
        viz = NetworkVisualizer(sample_flight_data)
        viz.build_network_graph()
        stats = viz.get_network_stats()
        
        assert 'is_connected' in stats
        assert isinstance(stats['is_connected'], bool)


class TestLayoutAlgorithms:
    """Test different layout algorithms"""
    
    @pytest.mark.parametrize('layout_type', [
        'spring', 'circular', 'kamada_kawai', 'shell'
    ])
    def test_layout_types(self, sample_flight_data, sample_hubs, layout_type):
        """Test different layout algorithms"""
        from network_viz import NetworkVisualizer
        
        viz = NetworkVisualizer(sample_flight_data, hubs=sample_hubs)
        fig = viz.create_plotly_network(
            origin='ATL',
            destinations=['JFK', 'LAX'],
            layout_type=layout_type
        )
        
        assert isinstance(fig, go.Figure)
        assert len(fig.data) > 0


class TestEdgeLabels:
    """Test edge label functionality"""
    
    def test_edge_labels_shown(self, sample_flight_data, sample_hubs):
        """Test edge labels are displayed"""
        from network_viz import NetworkVisualizer
        
        viz = NetworkVisualizer(sample_flight_data, hubs=sample_hubs)
        fig = viz.create_plotly_network(
            origin='ATL',
            destinations=['JFK', 'LAX'],
            show_edge_labels=True
        )
        
        # Check for text traces (edge labels)
        text_traces = [t for t in fig.data if hasattr(t, 'mode') and 'text' in t.mode]
        assert len(text_traces) > 0
    
    def test_edge_labels_hidden(self, sample_flight_data, sample_hubs):
        """Test edge labels can be hidden"""
        from network_viz import NetworkVisualizer
        
        viz = NetworkVisualizer(sample_flight_data, hubs=sample_hubs)
        fig = viz.create_plotly_network(
            origin='ATL',
            destinations=['JFK', 'LAX'],
            show_edge_labels=False
        )
        
        assert isinstance(fig, go.Figure)


class TestIntegrationWithProcessor:
    """Test integration with AirlineDataProcessor"""
    
    def test_processor_integration(self, sample_flight_data, sample_hubs):
        """Test integration with processor class"""
        from network_viz import NetworkVisualizer
        
        # Simulate processor object
        class MockProcessor:
            def __init__(self):
                self.df_flights = sample_flight_data
                self.hubs = sample_hubs
        
        processor = MockProcessor()
        
        # Create visualizer from processor
        viz = NetworkVisualizer(processor.df_flights, hubs=processor.hubs)
        fig = viz.create_hub_network(selected_hub='ATL')
        
        assert isinstance(fig, go.Figure)


class TestPerformance:
    """Test performance with larger datasets"""
    
    def test_large_network_performance(self):
        """Test performance with larger network"""
        import time
        from network_viz import NetworkVisualizer
        
        # Create larger dataset
        n_flights = 10000
        airports = ['ATL', 'JFK', 'LAX', 'ORD', 'DFW', 'DEN', 'SFO', 'SEA']
        
        data = []
        for i in range(n_flights):
            import random
            origin = random.choice(airports)
            dest = random.choice([a for a in airports if a != origin])
            
            data.append({
                'Origin Airport': origin,
                'Destination Airport': dest,
                'Date': datetime(2024, 9, 1) + timedelta(days=i % 30),
                'Flight Number': f'DL{i+1000}'
            })
        
        df_large = pd.DataFrame(data)
        
        viz = NetworkVisualizer(df_large)
        
        # Time the graph building
        start = time.time()
        G = viz.build_network_graph()
        build_time = time.time() - start
        
        # Should complete in reasonable time
        assert build_time < 5.0  # 5 seconds max
        assert G.number_of_nodes() > 0
    
    def test_visualization_performance(self, sample_flight_data, sample_hubs):
        """Test visualization generation performance"""
        import time
        from network_viz import NetworkVisualizer
        
        viz = NetworkVisualizer(sample_flight_data, hubs=sample_hubs)
        
        start = time.time()
        fig = viz.create_plotly_network(
            origin='ATL',
            destinations=['JFK', 'LAX', 'ORD']
        )
        viz_time = time.time() - start
        
        # Should generate figure quickly
        assert viz_time < 2.0  # 2 seconds max
        assert isinstance(fig, go.Figure)


# Run tests with:
# pytest tests/test_network_viz.py -v --cov
