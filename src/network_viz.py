"""
Network Visualization Module - Plotly Interactive Version
For Jupyter notebooks with interactive visualizations
"""

import pandas as pd
import numpy as np
import networkx as nx
import plotly.graph_objects as go
from typing import Set, Optional, Dict

class NetworkVisualizer:
    """
    Create interactive network visualizations using Plotly.
    """
    
    def __init__(self, df_flights: pd.DataFrame, hubs: Set[str] = None):
        """
        Initialize visualizer with flight data and hubs.
        
        Parameters:
        -----------
        df_flights : pd.DataFrame
            Flight data with 'Origin Airport' and 'Destination Airport' columns
        hubs : Set[str]
            Set of hub airport codes
        """
        self.df_flights = df_flights
        self.hubs = hubs if hubs else set()
        self.G = None
        
        if self.df_flights is None or self.df_flights.empty:
            raise ValueError("Flight data cannot be empty")
    
    def _build_network_graph(self, filter_type='hub-to-hub', selected_hub=None):
        """
        Build NetworkX graph from flight data.
        
        Parameters:
        -----------
        filter_type : str
            'hub-to-hub', 'all-hub', or 'single-hub'
        selected_hub : str
            Specific hub to focus on (for single-hub filter)
        """
        # Filter flights based on type
        if filter_type == 'hub-to-hub':
            df_filtered = self.df_flights[
                (self.df_flights['Origin Airport'].isin(self.hubs)) &
                (self.df_flights['Destination Airport'].isin(self.hubs))
            ]
        elif filter_type == 'single-hub' and selected_hub:
            df_filtered = self.df_flights[
                ((self.df_flights['Origin Airport'] == selected_hub) &
                 (self.df_flights['Destination Airport'].isin(self.hubs))) |
                ((self.df_flights['Destination Airport'] == selected_hub) &
                 (self.df_flights['Origin Airport'].isin(self.hubs)))
            ]
        else:  # all-hub
            df_filtered = self.df_flights[
                (self.df_flights['Origin Airport'].isin(self.hubs)) |
                (self.df_flights['Destination Airport'].isin(self.hubs))
            ]
        
        # Aggregate routes
        route_counts = (df_filtered.groupby(['Origin Airport', 'Destination Airport'])
                       .size()
                       .reset_index(name='Frequency'))
        
        # Create directed graph
        G = nx.DiGraph()
        for _, row in route_counts.iterrows():
            if row['Origin Airport'] != row['Destination Airport']:
                G.add_edge(
                    row['Origin Airport'],
                    row['Destination Airport'],
                    weight=row['Frequency']
                )
        
        self.G = G
        return G
    
    def create_hub_network(self, selected_hub: str = None, layout='spring'):
        """
        Create interactive Plotly network visualization.
        
        Parameters:
        -----------
        selected_hub : str, optional
            If provided, focuses on this hub's connections
        layout : str
            Layout algorithm: 'spring', 'circular', 'kamada_kawai'
        
        Returns:
        --------
        plotly.graph_objects.Figure
        """
        # Build graph
        if selected_hub:
            G = self._build_network_graph(filter_type='single-hub', selected_hub=selected_hub)
            title = f"Hub Network - {selected_hub} Connections"
        else:
            G = self._build_network_graph(filter_type='hub-to-hub')
            title = "Hub-to-Hub Network"
        
        if G.number_of_nodes() == 0:
            print("No network data to visualize")
            return go.Figure()
        
        # Calculate layout
        if layout == 'spring':
            pos = nx.spring_layout(G, k=2, iterations=50, seed=42)
        elif layout == 'circular':
            pos = nx.circular_layout(G)
        else:  # kamada_kawai
            pos = nx.kamada_kawai_layout(G)
        
        # Create edge traces
        edge_trace = []
        edge_weights = [G[u][v]['weight'] for u, v in G.edges()]
        max_weight = max(edge_weights) if edge_weights else 1
        
        for edge in G.edges():
            x0, y0 = pos[edge[0]]
            x1, y1 = pos[edge[1]]
            weight = G[edge[0]][edge[1]]['weight']
            
            # Edge width based on frequency
            edge_width = 0.5 + 4 * (weight / max_weight)
            
            edge_trace.append(
                go.Scatter(
                    x=[x0, x1, None],
                    y=[y0, y1, None],
                    mode='lines',
                    line=dict(width=edge_width, color='rgba(125,125,125,0.3)'),
                    hoverinfo='text',
                    text=f"{edge[0]} → {edge[1]}<br>Flights: {weight}",
                    showlegend=False
                )
            )
        
        # Create node trace
        node_x = []
        node_y = []
        node_text = []
        node_color = []
        node_size = []
        
        for node in G.nodes():
            x, y = pos[node]
            node_x.append(x)
            node_y.append(y)
            
            # Node info
            degree = G.degree(node)
            node_text.append(f"{node}<br>Connections: {degree}")
            
            # Color: red for selected hub or hubs, blue otherwise
            if selected_hub and node == selected_hub:
                node_color.append('red')
                node_size.append(30)
            elif node in self.hubs:
                node_color.append('darkred')
                node_size.append(25)
            else:
                node_color.append('lightblue')
                node_size.append(20)
        
        node_trace = go.Scatter(
            x=node_x,
            y=node_y,
            mode='markers+text',
            text=[node for node in G.nodes()],
            textposition="top center",
            hoverinfo='text',
            hovertext=node_text,
            marker=dict(
                size=node_size,
                color=node_color,
                line=dict(width=2, color='black')
            ),
            showlegend=False
        )
        
        # Create figure
        fig = go.Figure(
            data=edge_trace + [node_trace],
            layout=go.Layout(
                title=dict(text=title, x=0.5, xanchor='center'),
                showlegend=False,
                hovermode='closest',
                margin=dict(b=20, l=5, r=5, t=40),
                xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                plot_bgcolor='white'
            )
        )
        
        return fig
    
    def get_network_stats(self) -> Dict:
        """
        Get network statistics.
        
        Returns:
        --------
        dict with network metrics
        """
        if self.G is None:
            self._build_network_graph(filter_type='hub-to-hub')
        
        if self.G.number_of_nodes() == 0:
            return {
                'nodes': 0,
                'edges': 0,
                'density': 0,
                'avg_degree': 0
            }
        
        degrees = dict(self.G.degree())
        
        return {
            'nodes': self.G.number_of_nodes(),
            'edges': self.G.number_of_edges(),
            'density': nx.density(self.G),
            'avg_degree': sum(degrees.values()) / len(degrees) if degrees else 0,
            'max_degree': max(degrees.values()) if degrees else 0,
            'min_degree': min(degrees.values()) if degrees else 0
        }
    
    def create_degree_distribution(self):
        """
        Create degree distribution plot.
        
        Returns:
        --------
        plotly.graph_objects.Figure
        """
        if self.G is None:
            self._build_network_graph(filter_type='hub-to-hub')
        
        degrees = [d for n, d in self.G.degree()]
        
        fig = go.Figure(data=[
            go.Histogram(x=degrees, nbinsx=20)
        ])
        
        fig.update_layout(
            title="Network Degree Distribution",
            xaxis_title="Number of Connections",
            yaxis_title="Number of Airports",
            showlegend=False
        )
        
        return fig
