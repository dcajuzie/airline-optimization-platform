"""
Network Visualization Example
examples/06_network_visualization.py

Demonstrates network analysis and visualization capabilities
"""

import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

from src.airline_processorv2 import AirlineDataProcessor
from src.network_viz import NetworkVisualizer
import pandas as pd


def example_1_basic_network():
    """Example 1: Basic Origin-to-Destinations Network"""
    print("="*60)
    print("EXAMPLE 1: Basic Origin-to-Destinations Network")
    print("="*60)
    
    # Initialize processor
    processor = AirlineDataProcessor(airline='delta', planning_year=2025)
    
    # Load flight data
    print("\nLoading flight data...")
    df_flights = processor.load_operational_flights_df(max_workers=4)
    
    # Identify hubs
    print("\nIdentifying hub airports...")
    hub_results = processor.identify_hubs(df_flights)
    hubs = processor.hubs
    
    print(f"Identified {len(hubs)} hubs: {sorted(hubs)}")
    
    # Create visualizer with hubs
    viz = NetworkVisualizer(df_flights, hubs=hubs)
    
    # Create hub-to-hub network
    print("\nBuilding hub-to-hub network...")
    fig = viz.create_hub_network(
        selected_hub='ATL',
        layout_type='shell'
    )
    
    # Get network statistics
    viz.build_network_graph(hub_only=True)
    stats = viz.get_network_stats()
    
    print(f"\nHub Network Statistics:")
    print(f"  Nodes (Hubs): {stats['nodes']}")
    print(f"  Edges (Routes): {stats['edges']}")
    print(f"  Network Density: {stats['density']:.3f}")
    print(f"  Avg Degree: {stats['avg_degree']:.2f}")
    print(f"  Connected: {stats['is_connected']}")
    
    # Save visualization
    output_path = Path('data/network_graphs/example2_hub_network.html')
    fig.write_html(str(output_path))
    
    print(f"\n✅ Hub network saved to: {output_path}")
    
    return fig, stats


def example_3_compare_layouts():
    """Example 3: Compare Different Layout Algorithms"""
    print("\n" + "="*60)
    print("EXAMPLE 3: Compare Layout Algorithms")
    print("="*60)
    
    # Initialize processor
    processor = AirlineDataProcessor(airline='delta', planning_year=2025)
    df_flights = processor.load_operational_flights_df(max_workers=4)
    processor.identify_hubs(df_flights)
    
    # Create visualizer
    viz = NetworkVisualizer(df_flights, hubs=processor.hubs)
    
    # Test different layouts
    layouts = ['spring', 'circular', 'kamada_kawai', 'shell']
    origin = 'ATL'
    destinations = ['JFK', 'LAX', 'ORD', 'DFW', 'DEN', 'SEA', 'SFO', 'BOS']
    
    print(f"\nTesting {len(layouts)} layout algorithms...")
    
    for layout in layouts:
        print(f"\n  Creating {layout} layout...")
        
        fig = viz.create_plotly_network(
            origin=origin,
            destinations=destinations,
            title=f"{origin} Network - {layout.capitalize()} Layout",
            layout_type=layout,
            show_edge_labels=True
        )
        
        output_path = Path(f'data/network_graphs/example3_layout_{layout}.html')
        fig.write_html(str(output_path))
        
        print(f"    ✅ Saved: {output_path.name}")
    
    print(f"\n✅ All layouts saved to: data/network_graphs/")
    print(f"   Open each to compare visual differences")


def example_4_network_metrics():
    """Example 4: Calculate Network Metrics"""
    print("\n" + "="*60)
    print("EXAMPLE 4: Network Metrics Analysis")
    print("="*60)
    
    # Initialize processor
    processor = AirlineDataProcessor(airline='delta', planning_year=2025)
    df_flights = processor.load_operational_flights_df(max_workers=4)
    processor.identify_hubs(df_flights)
    
    # Create visualizer
    viz = NetworkVisualizer(df_flights, hubs=processor.hubs)
    
    print("\nAnalyzing network metrics...")
    
    # Build full network
    G = viz.build_network_graph()
    
    # Basic metrics
    print(f"\n📊 NETWORK OVERVIEW:")
    print(f"   Airports (Nodes): {G.number_of_nodes()}")
    print(f"   Routes (Edges): {G.number_of_edges()}")
    
    # Degree centrality (which airports are most connected)
    print(f"\n📍 MOST CONNECTED AIRPORTS (Degree Centrality):")
    degree_centrality = nx.degree_centrality(G)
    top_connected = sorted(degree_centrality.items(), key=lambda x: x[1], reverse=True)[:10]
    
    for i, (airport, centrality) in enumerate(top_connected, 1):
        hub_marker = " [HUB]" if airport in processor.hubs else ""
        print(f"   {i:2d}. {airport}{hub_marker:6}: {centrality:.3f}")
    
    # Betweenness centrality (which airports are key connectors)
    print(f"\n🔗 KEY CONNECTOR AIRPORTS (Betweenness Centrality):")
    betweenness = nx.betweenness_centrality(G)
    top_betweenness = sorted(betweenness.items(), key=lambda x: x[1], reverse=True)[:10]
    
    for i, (airport, centrality) in enumerate(top_betweenness, 1):
        hub_marker = " [HUB]" if airport in processor.hubs else ""
        print(f"   {i:2d}. {airport}{hub_marker:6}: {centrality:.3f}")
    
    # PageRank (which airports are most "important")
    print(f"\n⭐ MOST IMPORTANT AIRPORTS (PageRank):")
    pagerank = nx.pagerank(G)
    top_pagerank = sorted(pagerank.items(), key=lambda x: x[1], reverse=True)[:10]
    
    for i, (airport, rank) in enumerate(top_pagerank, 1):
        hub_marker = " [HUB]" if airport in processor.hubs else ""
        print(f"   {i:2d}. {airport}{hub_marker:6}: {rank:.4f}")
    
    # Export metrics to CSV
    metrics_data = []
    for airport in G.nodes():
        metrics_data.append({
            'airport': airport,
            'is_hub': airport in processor.hubs,
            'degree_centrality': degree_centrality.get(airport, 0),
            'betweenness_centrality': betweenness.get(airport, 0),
            'pagerank': pagerank.get(airport, 0),
            'in_degree': G.in_degree(airport),
            'out_degree': G.out_degree(airport)
        })
    
    metrics_df = pd.DataFrame(metrics_data)
    metrics_df = metrics_df.sort_values('pagerank', ascending=False)
    
    output_path = Path('data/network_graphs/network_metrics.csv')
    metrics_df.to_csv(output_path, index=False)
    
    print(f"\n✅ Network metrics exported to: {output_path}")
    
    return metrics_df


def example_5_route_analysis():
    """Example 5: Analyze Specific Routes"""
    print("\n" + "="*60)
    print("EXAMPLE 5: Route-Specific Analysis")
    print("="*60)
    
    # Initialize processor
    processor = AirlineDataProcessor(airline='delta', planning_year=2025)
    df_flights = processor.load_operational_flights_df(max_workers=4)
    
    # Analyze specific route
    origin = 'ATL'
    destination = 'LAX'
    
    print(f"\nAnalyzing route: {origin} → {destination}")
    
    # Get route data
    route_flights = df_flights[
        (df_flights['Origin Airport'] == origin) &
        (df_flights['Destination Airport'] == destination)
    ]
    
    print(f"\n📊 ROUTE STATISTICS:")
    print(f"   Total Flights: {len(route_flights)}")
    
    if len(route_flights) > 0:
        # Daily pattern
        daily_flights = route_flights.groupby(route_flights['Date'].dt.date).size()
        print(f"   Avg Daily Flights: {daily_flights.mean():.1f}")
        print(f"   Peak Day: {daily_flights.max()} flights")
        print(f"   Low Day: {daily_flights.min()} flights")
        
        # Aircraft types
        if 'Aircraft Type' in route_flights.columns:
            aircraft = route_flights['Aircraft Type'].value_counts()
            print(f"\n✈️  AIRCRAFT TYPES:")
            for ac_type, count in aircraft.head(5).items():
                pct = (count / len(route_flights)) * 100
                print(f"   {ac_type}: {count} flights ({pct:.1f}%)")
    
    # Create network showing this route
    viz = NetworkVisualizer(df_flights)
    fig = viz.create_plotly_network(
        origin=origin,
        destinations=[destination],
        title=f"Route Analysis: {origin} → {destination}",
        layout_type='spring'
    )
    
    output_path = Path(f'data/network_graphs/example5_route_{origin}_{destination}.html')
    fig.write_html(str(output_path))
    
    print(f"\n✅ Route visualization saved to: {output_path}")


def example_6_solution_network():
    """Example 6: Visualize Optimization Solution as Network"""
    print("\n" + "="*60)
    print("EXAMPLE 6: Optimization Solution Network")
    print("="*60)
    
    # This example shows how to visualize an optimization solution
    # You would integrate this with your optimization module
    
    print("\nThis example demonstrates network visualization of optimization solutions")
    print("Integration points:")
    print("  1. After solving fleet assignment, extract assigned routes")
    print("  2. Create network graph from solution assignments")
    print("  3. Color-code nodes/edges by solution metrics (cost, utilization)")
    print("  4. Highlight problematic routes or underutilized aircraft")
    
    print("\nExample integration code:")
    print("""
    # After optimization
    solution = optimizer.solve(problem)
    assignments = solution.assignments
    
    # Build network from solution
    solution_graph = nx.DiGraph()
    for _, row in assignments.iterrows():
        origin = row['origin']
        dest = row['destination']
        aircraft = row['tail_number']
        
        solution_graph.add_edge(
            origin, dest,
            aircraft=aircraft,
            cost=row.get('cost', 0)
        )
    
    # Visualize with custom coloring
    # (Color nodes by utilization, edges by cost)
    """)
    
    print("\n💡 This would be integrated into your optimization workflow")


def main():
    """Run all examples"""
    print("\n" + "="*60)
    print("NETWORK VISUALIZATION EXAMPLES")
    print("="*60)
    print("\nThese examples demonstrate:")
    print("  - Basic origin-to-destinations networks")
    print("  - Hub-to-hub network analysis")
    print("  - Layout algorithm comparison")
    print("  - Network metrics calculation")
    print("  - Route-specific analysis")
    print("  - Optimization solution visualization")
    
    try:
        # Run examples
        print("\n🚀 Starting examples...")
        
        # Example 1
        fig1 = example_1_basic_network()
        
        # Example 2
        fig2, stats = example_2_hub_network()
        
        # Example 3
        example_3_compare_layouts()
        
        # Example 4
        metrics_df = example_4_network_metrics()
        
        # Example 5
        example_5_route_analysis()
        
        # Example 6
        example_6_solution_network()
        
        print("\n" + "="*60)
        print("✅ ALL EXAMPLES COMPLETED SUCCESSFULLY")
        print("="*60)
        print("\n📁 Output files saved to: data/network_graphs/")
        print("\nNext steps:")
        print("  1. Open HTML files in browser for interactive visualization")
        print("  2. Review network_metrics.csv for detailed analysis")
        print("  3. Integrate network visualization into your dashboard")
        print("  4. Use for optimization solution analysis")
        
    except Exception as e:
        print(f"\n❌ Error running examples: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
 Load flight data
    print("\nLoading flight data...")
    df_flights = processor.load_operational_flights_df(max_workers=4)
    print(f"Loaded {len(df_flights):,} flight records")
    
    # Create visualizer
    viz = NetworkVisualizer(df_flights)
    
    # Select origin and top destinations
    origin = 'ATL'
    
    # Get top 10 destinations from ATL
    atl_flights = df_flights[df_flights['Origin Airport'] == origin]
    top_dests = atl_flights['Destination Airport'].value_counts().head(10).index.tolist()
    
    print(f"\nCreating network from {origin} to top 10 destinations...")
    print(f"Destinations: {top_dests}")
    
    # Create visualization
    fig = viz.create_plotly_network(
        origin=origin,
        destinations=top_dests,
        title=f"Top 10 Destinations from {origin}",
        layout_type='shell',
        show_edge_labels=True
    )
    
    # Save to HTML
    output_path = Path('data/network_graphs/example1_basic_network.html')
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(output_path))
    
    print(f"\n✅ Network visualization saved to: {output_path}")
    print(f"   Open in browser to view interactive graph")
    
    return fig


def example_2_hub_network():
    """Example 2: Hub-to-Hub Network Analysis"""
    print("\n" + "="*60)
    print("EXAMPLE 2: Hub-to-Hub Network")
    print("="*60)
    
    # Initialize processor
    processor = AirlineDataProcessor(airline='delta', planning_year=2025)
    
    #
