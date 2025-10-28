"""
Fleet Optimization OR Planning Dashboard - FIXED VERSION
Data Query, Discovery, Preparation & Analysis

Run with: streamlit run or_planning_dashboard.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import sys
from pathlib import Path
from datetime import datetime, timedelta
import json
import networkx as nx
from typing import List, Optional

# Add project root
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

# Import processor
try:
    from airline_processorv2 import AirlineDataProcessor
    PROCESSOR_AVAILABLE = True
except:
    PROCESSOR_AVAILABLE = False

# Import optimization modules
try:
    from fleet_optimization import OptimizationProblem, OptimizationSolution, FleetOptimizer
    OPTIMIZATION_AVAILABLE = True
except:
    OPTIMIZATION_AVAILABLE = False

# Check for Anthropic
try:
    import anthropic
    ANTHROPIC_AVAILABLE = True
except:
    ANTHROPIC_AVAILABLE = False

# Check for Gurobi
try:
    import gurobipy as gp
    from gurobipy import GRB
    GUROBI_AVAILABLE = True
except:
    GUROBI_AVAILABLE = False

# =============================================================================
# PAGE CONFIG
# =============================================================================
st.set_page_config(
    page_title="OR Dashboard - Data & Analysis",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .stMetric {
        background-color: #f0f2f6;
        padding: 10px;
        border-radius: 5px;
    }
</style>
""", unsafe_allow_html=True)

# =============================================================================
# SESSION STATE
# =============================================================================
if 'processor' not in st.session_state:
    st.session_state.processor = None
if 'data_loaded' not in st.session_state:
    st.session_state.data_loaded = False
if 'query_history' not in st.session_state:
    st.session_state.query_history = []
if 'anthropic_client' not in st.session_state:
    st.session_state.anthropic_client = None
if 'current_query' not in st.session_state:
    st.session_state.current_query = ""
if 'optimization_problems' not in st.session_state:
    st.session_state.optimization_problems = {}
if 'optimization_solutions' not in st.session_state:
    st.session_state.optimization_solutions = {}
if 'current_problem' not in st.session_state:
    st.session_state.current_problem = None
if 'current_solution' not in st.session_state:
    st.session_state.current_solution = None
if 'optimizer' not in st.session_state:
    st.session_state.optimizer = None

# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

@st.cache_resource
def initialize_processor(airline: str = 'delta', planning_year: int = 2025):
    """Initialize the airline data processor"""
    try:
        processor = AirlineDataProcessor(
            airline=airline,
            planning_year=planning_year,
            s3_bucket="airline.planning"
        )
        return processor
    except Exception as e:
        st.error(f"Failed to initialize processor: {e}")
        return None

def load_operational_data(processor, max_workers: int = 8):
    """Load operational flight data"""
    try:
        with st.spinner("Loading operational flight data..."):
            df_flights = processor.load_operational_flights_df(max_workers=max_workers)
            st.success(f"✅ Loaded {len(df_flights):,} flight records")
            return df_flights
    except Exception as e:
        st.error(f"Failed to load flight data: {e}")
        return None

def load_aircraft_data(processor):
    """Load aircraft specifications"""
    try:
        with st.spinner("Loading aircraft data..."):
            df_aircraft = processor.process_aircraft()
            st.success(f"✅ Loaded {len(df_aircraft)} aircraft")
            return df_aircraft
    except Exception as e:
        st.error(f"Failed to load aircraft: {e}")
        return None

def create_network_from_origin(df_flights: pd.DataFrame, 
                               origin: str, 
                               destinations: List[str],
                               hubs: set = None) -> go.Figure:
    """
    Create network visualization from origin to destinations.
    Fixed version - no deprecated Plotly syntax.
    """
    hubs = hubs or set()
    
    # Build graph
    G = nx.DiGraph()
    
    for dest in destinations:
        # Outbound flights
        outbound = df_flights[
            (df_flights['Origin Airport'] == origin) & 
            (df_flights['Destination Airport'] == dest)
        ]
        if len(outbound) > 0:
            G.add_edge(origin, dest, weight=len(outbound), flights=len(outbound))
        
        # Inbound flights (reverse)
        inbound = df_flights[
            (df_flights['Origin Airport'] == dest) & 
            (df_flights['Destination Airport'] == origin)
        ]
        if len(inbound) > 0:
            G.add_edge(dest, origin, weight=len(inbound), flights=len(inbound))
    
    if G.number_of_nodes() == 0:
        # Empty figure with message
        fig = go.Figure()
        fig.add_annotation(
            text=f"No connections found from {origin}",
            xref="paper", yref="paper",
            x=0.5, y=0.5, showarrow=False,
            font=dict(size=16, color='red')
        )
        fig.update_layout(
            xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            plot_bgcolor='white'
        )
        return fig
    
    # Layout - shell with origin in center
    shells = [[origin], [n for n in G.nodes() if n != origin]]
    pos = nx.shell_layout(G, nlist=shells)
    
    # Create edge traces
    edge_traces = []
    for edge in G.edges():
        x0, y0 = pos[edge[0]]
        x1, y1 = pos[edge[1]]
        weight = G[edge[0]][edge[1]].get('flights', 1)
        
        # Edge line
        edge_trace = go.Scatter(
            x=[x0, x1, None],
            y=[y0, y1, None],
            mode='lines',
            line=dict(
                width=max(1, min(np.log1p(weight) * 2, 8)),
                color='rgba(100, 100, 100, 0.5)'
            ),
            hovertext=f"{edge[0]} → {edge[1]}: {weight} flights",
            hoverinfo='text',
            showlegend=False
        )
        edge_traces.append(edge_trace)
        
        # Add arrow annotation
        mid_x = (x0 + x1) / 2
        mid_y = (y0 + y1) / 2
        
        # Edge label
        label_trace = go.Scatter(
            x=[mid_x],
            y=[mid_y],
            mode='text',
            text=[str(weight)],
            textfont=dict(size=11, color='darkblue', family='Arial Black'),  # Changed from size=9, color='red'
            textposition='middle center',  # Added explicit positioning
            hoverinfo='none',
            showlegend=False
        )
        edge_traces.append(label_trace)
    
    # Create node trace
    node_x = []
    node_y = []
    node_text = []
    node_labels = []
    node_colors = []
    node_sizes = []
    
    for node in G.nodes():
        x, y = pos[node]
        node_x.append(x)
        node_y.append(y)
        
        degree = G.degree(node)
        in_deg = G.in_degree(node)
        out_deg = G.out_degree(node)
        
        # Node appearance
        if node == origin:
            color = 'red'
            size = 30
        elif node in hubs:
            color = 'orange'
            size = 22
        else:
            color = 'lightblue'
            size = 18
        
        node_colors.append(color)
        node_sizes.append(size)
        node_labels.append(node)
        
        # Hover text
        hover = f"<b>{node}</b><br>"
        hover += f"Total: {degree} connections<br>"
        hover += f"From {origin}: {in_deg}<br>"
        hover += f"To {origin}: {out_deg}"
        if node in hubs:
            hover += "<br><i>(Hub Airport)</i>"
        if node == origin:
            hover += "<br><i>(Origin)</i>"
        
        node_text.append(hover)
    
    node_trace = go.Scatter(
        x=node_x,
        y=node_y,
        mode='markers+text',
        text=node_labels,
        textposition='top center',
        textfont=dict(size=11, color='black', family='Arial Bold'),
        hovertext=node_text,
        hoverinfo='text',
        marker=dict(
            size=node_sizes,
            color=node_colors,
            line=dict(width=2, color='black')
        ),
        showlegend=False
    )
    
    # Create figure
    fig = go.Figure(data=edge_traces + [node_trace])
    
    # FIXED: Proper title formatting (no deprecated titlefont)
    fig.update_layout(
        title=dict(
            text=f"Network from {origin} to {len(destinations)} destinations",
            font=dict(size=16, family='Arial, sans-serif')
        ),
        showlegend=False,
        hovermode='closest',
        margin=dict(b=20, l=20, r=20, t=60),
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        plot_bgcolor='white',
        width=1000,
        height=700
    )
    
    return fig

# =============================================================================
# LLM QUERY FUNCTIONS
# =============================================================================

def extract_processor_methods(processor):
    """Extract available methods and data attributes from processor"""
    catalog = {
        'data_attributes': [],
        'dataframe_info': {}
    }
    
    if hasattr(processor, 'df_flights') and processor.df_flights is not None:
        df = processor.df_flights
        catalog['data_attributes'].append({
            'name': 'df_flights',
            'type': 'DataFrame',
            'rows': len(df),
            'columns': list(df.columns),
            'description': 'Main operational flight data'
        })
        
        catalog['dataframe_info']['df_flights'] = {
            'columns': list(df.columns),
            'sample_values': {col: df[col].dropna().head(3).tolist() for col in df.columns[:10]}
        }
    
    if hasattr(processor, 'hubs') and processor.hubs:
        catalog['data_attributes'].append({
            'name': 'hubs',
            'type': 'set',
            'value': sorted(processor.hubs),
            'description': 'Identified hub airports'
        })
    
    return catalog

def generate_llm_query_code(query: str, anthropic_client, catalog: dict) -> str:
    """Generate Python code to answer user query"""
    data_context = []
    data_context.append("## Available Data:\n")
    
    for attr in catalog['data_attributes']:
        if attr['type'] == 'DataFrame':
            data_context.append(f"- processor.{attr['name']}: {attr['description']}")
            data_context.append(f"  Rows: {attr['rows']:,}, Columns: {len(attr['columns'])}")
            data_context.append(f"  Key columns: {', '.join(attr['columns'][:15])}")
        elif attr['type'] == 'set':
            data_context.append(f"- processor.{attr['name']}: {attr['description']}")
            data_context.append(f"  Values: {attr['value']}")
    
    data_context_str = '\n'.join(data_context)
    
    # Get actual column names from df_flights if available
    column_info = ""
    if 'dataframe_info' in catalog and 'df_flights' in catalog['dataframe_info']:
        cols = catalog['dataframe_info']['df_flights']['columns']
        column_info = f"""
**EXACT COLUMN NAMES in df_flights:**
{', '.join(cols)}
"""
    
    system_prompt = f"""You are a Python code generator for airline data analysis.

{data_context_str}

{column_info}

**CRITICAL RULES:**
1. **Use EXACT column names** from the list above
2. **Always check for missing data** - columns may exist but contain NaN values
3. **Airport columns**: 'Origin Airport' (departures), 'Destination Airport' (arrivals) - may contain NaN
4. **Time parsing**: 'Scheduled departure time' format is "HH:MM" - filter NaN first
5. **Date parsing**: Use format='mixed' with errors='coerce'
6. **ALWAYS validate data availability** before and after each filter
7. **Always provide context**: Date range, number of days, daily averages
8. **Always return**: answer_text, metrics, chart, data_table

**CRITICAL: Missing Data Handling**
IMPORTANT: Only filter NaN values in columns REQUIRED for the specific query!
DO NOT blanket filter all NaN dates or other columns unnecessarily.

For each query:
1. Identify which columns are REQUIRED (e.g., 'Origin Airport' for ATL queries, 'Scheduled departure time' for time-based queries)
2. ONLY filter NaN in those required columns: `df = df[df['required_column'].notna()]`
3. Parse but don't filter other columns (e.g., parse dates but don't drop NaN dates unless the query is date-specific)
4. Check and report data quality on the FULL dataset before filtering

**WRONG** (drops too much data):
```python
df['Date'] = pd.to_datetime(df['Date'], format='mixed', errors='coerce')
df = df[df['Date'].notna()]  # ← Drops all flights with missing dates!
df_with_origin = df[df['Origin Airport'].notna()]
```

**CORRECT** (only filters what's needed):
```python
df['Date'] = pd.to_datetime(df['Date'], format='mixed', errors='coerce')
# For airport query, ONLY filter Origin Airport
df_filtered = df[df['Origin Airport'].notna()]
# Date filtering only needed if query asks about specific dates
```

**Data Quality Check Template:**
```python
# Check data availability
origin_available = df['Origin Airport'].notna().sum()
origin_pct = (origin_available / len(df) * 100) if len(df) > 0 else 0

if origin_pct < 50:
    answer_text = f"Data quality issue: Only {{origin_pct:.1f}}% of flights have Origin Airport data ({{origin_available:,}} of {{len(df):,}} flights)"
    metrics = [
        {{'label': 'Data Availability', 'value': f'{{origin_pct:.1f}}%'}},
        {{'label': 'Flights with Origin', 'value': f'{{origin_available:,}}'}},
        {{'label': 'Total Flights', 'value': f'{{len(df):,}}'}}
    ]
```

**COMMON PATTERNS WITH MISSING DATA HANDLING:**

## Pattern 1: Airport query WITH DATA QUALITY CHECKS
```python
df = processor.df_flights.copy()

# Parse dates (but DON'T filter yet - only filter columns needed for THIS query)
df['Date'] = pd.to_datetime(df['Date'], format='mixed', errors='coerce')

# Get date range from valid dates (for context)
valid_dates = df['Date'].dropna()
if len(valid_dates) > 0:
    date_range = valid_dates.agg(['min', 'max'])
    num_days = (date_range['max'] - date_range['min']).days + 1
else:
    num_days = 1

# CHECK DATA QUALITY FIRST
if 'Origin Airport' not in df.columns:
    answer_text = "Error: 'Origin Airport' column not found in dataset"
    metrics = [{{'label': 'Error', 'value': 'Missing column'}}]
    chart = None
    data_table = None
else:
    # Check how much origin data is available (BEFORE any filtering)
    total_flights = len(df)
    origin_available = df['Origin Airport'].notna().sum()
    origin_pct = (origin_available / total_flights * 100) if total_flights > 0 else 0
    
    if origin_pct < 10:
        # Critical data quality issue
        answer_text = f"Data quality issue: Origin Airport data is {{origin_pct:.1f}}% complete ({{origin_available:,}} of {{total_flights:,}} flights). Cannot reliably answer airport-specific queries."
        
        metrics = [
            {{'label': 'Data Completeness', 'value': f'{{origin_pct:.1f}}%'}},
            {{'label': 'Flights with Origin', 'value': f'{{origin_available:,}}'}},
            {{'label': 'Total Flights', 'value': f'{{total_flights:,}}'}}
        ]
        
        chart = None
        data_table = None
    else:
        # ONLY filter the ONE column we need: Origin Airport
        df_filtered = df[df['Origin Airport'].notna()].copy()
        result = df_filtered[df_filtered['Origin Airport'] == 'ATL']
        
        if len(result) == 0:
            # Show what airports ARE available
            available_airports = df_filtered['Origin Airport'].value_counts().head(10)
            
            answer_text = f"No flights from ATL found. Origin data: {{origin_pct:.1f}}% complete ({{origin_available:,}}/{{total_flights:,}} flights). Leading airport: {{available_airports.index[0]}} with {{available_airports.iloc[0]:,}} departures (avg {{available_airports.iloc[0]/num_days:.1f}}/day)"
            
            metrics = [
                {{'label': 'Data Completeness', 'value': f'{{origin_pct:.1f}}%'}},
                {{'label': 'ATL Flights', 'value': '0'}},
                {{'label': 'Top Airport', 'value': f'{{available_airports.index[0]}} ({{available_airports.iloc[0]:,}})'}},
                {{'label': 'Unique Airports', 'value': df_filtered['Origin Airport'].nunique()}}
            ]
            
            data_table = available_airports.reset_index()
            data_table.columns = ['Airport', 'Flights']
        else:
            # Success - compute stats
            daily_avg = len(result) / num_days if num_days > 0 else 0
            
            answer_text = f"Over {{num_days}} days: {{len(result):,}} flights from ATL (avg {{daily_avg:.1f}}/day). Dataset: {{total_flights:,}} total flights, Origin data {{origin_pct:.1f}}% complete"
            
            metrics = [
                {{'label': 'ATL Flights', 'value': f'{{len(result):,}}'}},
                {{'label': 'Daily Average', 'value': f'{{daily_avg:.1f}}'}},
                {{'label': 'Total Dataset', 'value': f'{{total_flights:,}}'}},
                {{'label': 'Data Completeness', 'value': f'{{origin_pct:.1f}}%'}}
            ]
            
            # For display, filter to rows with valid dates
            result_display = result[result['Date'].notna()]
            data_table = result_display[['Destination Airport', 'Date', 'Scheduled departure time']].head(50)

chart = None
```

## Pattern 2: Date + Airport query WITH DATA QUALITY
```python
df = processor.df_flights.copy()

# Parse dates
df['Date'] = pd.to_datetime(df['Date'], format='mixed', errors='coerce')
df = df[df['Date'].notna()]

date_range = df['Date'].agg(['min', 'max'])
num_days = (date_range['max'] - date_range['min']).days + 1

# Target date
target_date = pd.to_datetime('2024-09-04')
result_date = df[df['Date'] == target_date]

if len(result_date) == 0:
    answer_text = f"No data for {{target_date.strftime('%B %d, %Y')}}. Dataset: {{date_range['min'].strftime('%b %d')}} to {{date_range['max'].strftime('%b %d, %Y')}}"
    metrics = [{{'label': 'Status', 'value': 'Date not in dataset'}}]
    chart = None
    data_table = None
else:
    # CHECK ORIGIN DATA QUALITY
    total_on_date = len(result_date)
    origin_available = result_date['Origin Airport'].notna().sum()
    origin_pct = (origin_available / total_on_date * 100) if total_on_date > 0 else 0
    
    if origin_pct < 10:
        answer_text = f"On {{target_date.strftime('%B %d, %Y')}}: {{total_on_date:,}} flights, but Origin Airport data only {{origin_pct:.1f}}% complete. Cannot identify ATL flights reliably."
        
        metrics = [
            {{'label': 'Total Flights', 'value': f'{{total_on_date:,}}'}},
            {{'label': 'Origin Data Available', 'value': f'{{origin_pct:.1f}}%'}},
            {{'label': 'Flights with Origin', 'value': f'{{origin_available:,}}'}}
        ]
        
        chart = None
        data_table = None
    else:
        # Filter for ATL
        result_with_origin = result_date[result_date['Origin Airport'].notna()]
        result = result_with_origin[result_with_origin['Origin Airport'] == 'ATL']
        
        if len(result) == 0:
            # Show what airports exist
            airports = result_with_origin['Origin Airport'].value_counts().head(10)
            
            answer_text = f"On {{target_date.strftime('%B %d, %Y')}}: {{total_on_date:,}} flights, 0 from ATL. Origin data {{origin_pct:.1f}}% complete. Top airports: {{', '.join(airports.head(5).index.tolist())}}"
            
            metrics = [
                {{'label': 'Total Flights', 'value': f'{{total_on_date:,}}'}},
                {{'label': 'ATL Flights', 'value': '0'}},
                {{'label': 'Origin Data Complete', 'value': f'{{origin_pct:.1f}}%'}}
            ]
            
            data_table = airports.reset_index()
            data_table.columns = ['Airport', 'Flights']
        else:
            answer_text = f"On {{target_date.strftime('%B %d, %Y')}}: {{len(result):,}} flights from ATL (Origin data {{origin_pct:.1f}}% complete)"
            
            metrics = [
                {{'label': 'ATL Flights', 'value': f'{{len(result):,}}'}},
                {{'label': 'Total Flights on Date', 'value': f'{{total_on_date:,}}'}},
                {{'label': 'Data Quality', 'value': f'{{origin_pct:.1f}}% complete'}}
            ]
            
            data_table = result[['Destination Airport', 'Scheduled departure time', 'Flight Number']].head(50)

chart = None
```

## Pattern 3: General queries (no airport filter)
```python
df = processor.df_flights.copy()

# Parse dates (but don't filter - we want total count)
df['Date'] = pd.to_datetime(df['Date'], format='mixed', errors='coerce')

# Get date range from valid dates
valid_dates = df['Date'].dropna()
if len(valid_dates) > 0:
    date_range = valid_dates.agg(['min', 'max'])
    num_days = (date_range['max'] - date_range['min']).days + 1
else:
    num_days = 1

# Use FULL dataset for total count
total_flights = len(df)
daily_avg = total_flights / num_days if num_days > 0 else 0

answer_text = f"Dataset: {{total_flights:,}} flights over {{num_days}} days, avg {{daily_avg:.1f}}/day"

metrics = [
    {{'label': 'Total Flights', 'value': f'{{total_flights:,}}'}},
    {{'label': 'Daily Average', 'value': f'{{daily_avg:.1f}}'}},
    {{'label': 'Days', 'value': num_days}}
]

chart = None
# For display, show rows with valid dates
df_display = df[df['Date'].notna()]
data_table = df_display[['Date', 'Scheduled departure time']].head(50)
```

## Pattern 4: Time-based (no airport needed)
```python
df = processor.df_flights.copy()

# Parse dates
df['Date'] = pd.to_datetime(df['Date'], format='mixed', errors='coerce')

# Get date range from valid dates
valid_dates = df['Date'].dropna()
if len(valid_dates) > 0:
    date_range = valid_dates.agg(['min', 'max'])
    num_days = (date_range['max'] - date_range['min']).days + 1
else:
    num_days = 1

# Time filtering - ONLY filter the time column we need
if 'Scheduled departure time' in df.columns:
    # Filter only rows with valid departure time
    df_with_time = df[df['Scheduled departure time'].notna()].copy()
    
    if len(df_with_time) > 0:
        df_with_time['hour'] = df_with_time['Scheduled departure time'].str.split(':').str[0].astype(int, errors='ignore')
        result = df_with_time[(df_with_time['hour'] >= 19) & (df_with_time['hour'] < 22)]
        
        daily_avg = len(result) / num_days if num_days > 0 else 0
        
        answer_text = f"Over {{num_days}} days: {{len(result):,}} flights 7pm-10pm (avg {{daily_avg:.1f}}/day). Total dataset: {{len(df):,}} flights"
        
        metrics = [
            {{'label': 'Evening Flights', 'value': f'{{len(result):,}}'}},
            {{'label': 'Daily Average', 'value': f'{{daily_avg:.1f}}'}},
            {{'label': 'Period', 'value': f'{{num_days}} days'}},
            {{'label': 'Total Flights', 'value': f'{{len(df):,}}'}}
        ]
        
        data_table = result[['Date', 'Scheduled departure time']].head(50)
    else:
        answer_text = "No flights with valid departure times"
        metrics = []
        data_table = None
else:
    answer_text = "Scheduled departure time column not available"
    metrics = []
    data_table = None

chart = None
```

**KEY PRINCIPLES:**
1. **Always check data completeness** before filtering on airport columns
2. **Report data quality** in answer_text (e.g., "Origin data 45% complete")
3. **Fail gracefully** with helpful diagnostics when data is missing
4. **Show what IS available** when filters return no results
5. **For queries that don't need airports** (time-based, general stats), skip airport columns entirely

**OUTPUT FORMAT:**
```python
df = processor.df_flights.copy()

# Parse dates
df['Date'] = pd.to_datetime(df['Date'], format='mixed', errors='coerce')
df = df[df['Date'].notna()]

# Check data quality if using Origin/Destination
# ... your analysis with quality checks ...

answer_text = "Answer with data quality context"
metrics = [{{'label': 'Name', 'value': value}}]
chart = None
data_table = None
```

Generate ONLY executable Python code with data quality checks."""

    user_message = f"""Generate code for: {query}"""

    try:
        response = anthropic_client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=3000,
            temperature=0,
            messages=[{"role": "user", "content": f"{system_prompt}\n\n{user_message}"}]
        )
        
        code = response.content[0].text.strip()
        
        if '```python' in code:
            code = code.split('```python')[1].split('```')[0]
        elif '```' in code:
            code = code.split('```')[1].split('```')[0]
        
        return code.strip()
    
    except Exception as e:
        st.error(f"Error generating code: {e}")
        return None

def execute_query_code(code: str, processor):
    """Execute generated code with processor access"""
    result = {
        'success': False,
        'answer': None,
        'metrics': [],
        'chart': None,
        'data': None,
        'error': None,
        'code': code
    }
    
    try:
        safe_globals = {
            'processor': processor,
            'pd': pd,
            'np': np,
            'px': px,
            'go': go,
            'nx': nx,  # ADD THIS
            'datetime': datetime,
            'timedelta': timedelta,
            'create_network_from_origin': create_network_from_origin,  # ADD THIS
            'answer_text': None,
            'metrics': [],
            'chart': None,
            'data_table': None
        }
        
        exec(code, safe_globals)
        
        result['success'] = True
        result['answer'] = safe_globals.get('answer_text', 'Analysis complete')
        result['metrics'] = safe_globals.get('metrics', [])
        result['chart'] = safe_globals.get('chart')
        result['data'] = safe_globals.get('data_table')
        
    except Exception as e:
        result['error'] = str(e)
        result['answer'] = f"Error: {str(e)}"
    
    return result

# =============================================================================
# SIDEBAR
# =============================================================================

with st.sidebar:
    st.title("⚙️ Configuration")
    
    if not PROCESSOR_AVAILABLE:
        st.error("⚠️ airline_processorv2.py not found")
        st.stop()
    
    airline = st.text_input("Airline Code", value="delta")
    planning_year = st.number_input("Planning Year", value=2025, min_value=2024, max_value=2030)
    
    st.markdown("---")
    
    if st.button("🚀 Initialize System", type="primary", use_container_width=True):
        with st.spinner("Initializing..."):
            processor = initialize_processor(airline, planning_year)
            if processor:
                st.session_state.processor = processor
                # Initialize optimizer
                if OPTIMIZATION_AVAILABLE:
                    st.session_state.optimizer = FleetOptimizer()
                st.success("✅ System initialized")
                st.rerun()
    
    if st.session_state.processor:
        st.success("✅ Processor ready")
        
        st.markdown("---")
        st.subheader("📊 Data Loading")
        
        if st.button("Load Flight Data", use_container_width=True):
            df = load_operational_data(st.session_state.processor)
            if df is not None:
                st.session_state.data_loaded = True
                st.rerun()
        
        if st.button("Load Aircraft Data", use_container_width=True):
            df = load_aircraft_data(st.session_state.processor)
            if df is not None:
                st.rerun()
        
        st.markdown("---")
        st.subheader("🤖 AI Query System")
        
        if ANTHROPIC_AVAILABLE:
            anthropic_key = st.text_input("Anthropic API Key", type="password", key="api_key")
            
            if anthropic_key:
                try:
                    st.session_state.anthropic_client = anthropic.Anthropic(api_key=anthropic_key)
                    st.success("✅ AI Connected")
                except Exception as e:
                    st.error(f"Error: {e}")
        else:
            st.warning("⚠️ Install: pip install anthropic")
        
        st.markdown("---")
        
        if st.session_state.processor:
            proc = st.session_state.processor
            st.subheader("📈 System Status")
            
            if proc.df_flights is not None:
                st.metric("Flights", f"{len(proc.df_flights):,}")
            
            if hasattr(proc, 'hubs') and proc.hubs:
                st.metric("Hubs", len(proc.hubs))
                with st.expander("Hub Airports"):
                    for hub in sorted(proc.hubs):
                        st.write(f"• {hub}")
            
            if hasattr(proc, 'aircraft_capacity_map'):
                st.metric("Aircraft", len(proc.aircraft_capacity_map))
    
    st.markdown("---")
    st.caption("Fleet Optimization Dashboard")

# =============================================================================
# MAIN CONTENT
# =============================================================================

st.title("📊 OR Planning Dashboard - Data & Analysis")
st.markdown("**Data Discovery, Exploration & Preparation for Operations Research**")

if not st.session_state.processor:
    st.info("""
    ### 👈 Get Started
    
    1. **Initialize System** - Load the data processor
    2. **Load Flight Data** - Import operational data
    3. **Explore & Analyze** - Use the tabs below
    
    This dashboard provides:
    - 🤖 AI-powered data queries
    - 📊 Data discovery and exploration
    - ✈️ Fleet utilization analysis
    - 🗺️ Route network visualization
    - 💰 Cost and revenue analysis
    - 🎯 OR data preparation
    """)
    st.stop()

proc = st.session_state.processor

# =============================================================================
# TAB NAVIGATION - FIXED (removed duplicate tab 8)
# =============================================================================

tabs = st.tabs([
    "🤖 AI Query",
    "🏠 Overview",
    "📊 Data Explorer",
    "✈️ Fleet Analysis",
    "🗺️ Route Network",
    "💰 Economics",
    "🎯 OR Preparation",
    "🚀 Optimization",
    "📈 Solutions",
    "🌐 Network Viz"  
])

# =============================================================================
# TAB 0: AI QUERY
# =============================================================================

with tabs[0]:
    st.header("🤖 AI-Powered Data Query")
    
    if not proc or proc.df_flights is None:
        st.warning("⚠️ Load flight data first")
    elif not st.session_state.anthropic_client:
        st.error("⚠️ Enter Anthropic API key in sidebar")
    else:
        # Example queries
        examples = [
            "How many flights leave ATL between 7pm and 10pm?",
            "Flights from ATL on September 4, 2024",
            "Top 10 busiest routes",
            "Average delay by airport",
            "Aircraft utilization by tail number",
            "visualize delta's hub network",
            "show me the network from ATL to other 8 hubs",
            "what is the gate availability at IAH"
        ]
        
        st.subheader("💡 Example Queries")
        cols = st.columns(3)
        for i, example in enumerate(examples):
            with cols[i % 3]:
                if st.button(example, key=f"ex_{i}", use_container_width=True):
                    st.session_state.current_query = example
        
        st.markdown("---")
        
        query = st.text_area(
            "Ask a question about your data:",
            value=st.session_state.current_query,
            height=100,
            placeholder="E.g., How many flights departed ATL between 6am and 9am?"
        )
        
        col1, col2 = st.columns([3, 1])
        with col1:
            run_query = st.button("🔍 Run Query", type="primary", use_container_width=True)
        with col2:
            show_code = st.checkbox("Show code")
        
        if run_query and query:
            with st.spinner("🧠 Generating analysis..."):
                catalog = extract_processor_methods(proc)
                code = generate_llm_query_code(query, st.session_state.anthropic_client, catalog)
                
                if code:
                    with st.spinner("⚡ Executing query..."):
                        result = execute_query_code(code, proc)
                        st.session_state.query_history.append({
                            'timestamp': datetime.now(),
                            'query': query,
                            'result': result
                        })
                        st.rerun()
        
        if st.session_state.query_history:
            st.markdown("---")
            st.subheader("📊 Query Results")
            
            latest = st.session_state.query_history[-1]
            
            col1, col2 = st.columns([3, 1])
            with col1:
                st.markdown(f"**Query:** {latest['query']}")
            with col2:
                st.caption(latest['timestamp'].strftime('%H:%M:%S'))
            
            result = latest['result']
            
            if result['success']:
                st.success("✅ Query executed successfully")
            else:
                st.error("❌ Query failed")
            
            if show_code and result['code']:
                with st.expander("🔍 Generated Code"):
                    st.code(result['code'], language='python')
            
            if result['answer']:
                st.info(result['answer'])
            
            if result['error']:
                st.error(f"Error: {result['error']}")
            
            if result['metrics']:
                cols = st.columns(len(result['metrics']))
                for i, metric in enumerate(result['metrics']):
                    with cols[i]:
                        st.metric(metric['label'], metric['value'])
            
            if result['chart']:
                st.plotly_chart(result['chart'], use_container_width=True)
            
            if result['data'] is not None:
                st.subheader("📋 Data Table")
                st.dataframe(result['data'], use_container_width=True)
            
            if len(st.session_state.query_history) > 1:
                with st.expander("📜 Query History"):
                    for i, item in enumerate(reversed(st.session_state.query_history[:-1]), 1):
                        st.markdown(f"**{i}. {item['timestamp'].strftime('%H:%M:%S')}** - {item['query']}")
                        if item['result']['answer']:
                            st.caption(item['result']['answer'][:150] + "...")
                        st.markdown("---")

# =============================================================================
# TAB 1: OVERVIEW
# =============================================================================

with tabs[1]:
    st.header("System Overview")
    
    if proc.df_flights is None:
        st.warning("⚠️ Load flight data to see overview")
    else:
        # Key metrics
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Total Flights", f"{len(proc.df_flights):,}")
        
        with col2:
            unique_routes = proc.df_flights.groupby(['Origin Airport', 'Destination Airport']).ngroups
            st.metric("Unique Routes", f"{unique_routes:,}")
        
        with col3:
            if hasattr(proc, 'aircraft_capacity_map'):
                st.metric("Fleet Size", len(proc.aircraft_capacity_map))
        
        with col4:
            if hasattr(proc, 'hubs') and proc.hubs:
                st.metric("Hub Airports", len(proc.hubs))
        
        st.markdown("---")
        
        # Quick analysis
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("📅 Temporal Distribution")
            if 'Date' in proc.df_flights.columns:
                df_temp = proc.df_flights.copy()
                df_temp['Date'] = pd.to_datetime(df_temp['Date'])
                daily_flights = df_temp.groupby(df_temp['Date'].dt.date).size().reset_index()
                daily_flights.columns = ['Date', 'Flights']
                
                fig = px.line(daily_flights, x='Date', y='Flights', title="Daily Flight Volume")
                st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            st.subheader("🌍 Top Airports")
            airport_counts = proc.df_flights['Origin Airport'].value_counts().head(10)
            fig = px.bar(x=airport_counts.index, y=airport_counts.values,
                        labels={'x': 'Airport', 'y': 'Flights'},
                        title="Top 10 Airports by Departures")
            st.plotly_chart(fig, use_container_width=True)

# =============================================================================
# TAB 2: DATA EXPLORER
# =============================================================================

with tabs[2]:
    st.header("📊 Data Explorer")
    
    if proc.df_flights is None:
        st.warning("⚠️ Load flight data first")
    else:
        st.subheader("Dataset Information")
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Rows", f"{len(proc.df_flights):,}")
        with col2:
            st.metric("Columns", len(proc.df_flights.columns))
        with col3:
            if 'Date' in proc.df_flights.columns:
                date_range = proc.df_flights['Date'].agg(['min', 'max'])
                days = (pd.to_datetime(date_range['max']) - pd.to_datetime(date_range['min'])).days
                st.metric("Date Range", f"{days} days")
        
        st.markdown("---")
        
        st.subheader("🔍 Column Explorer")
        
        selected_col = st.selectbox(
            "Select column to analyze",
            options=proc.df_flights.columns.tolist()
        )
        
        if selected_col:
            col_data = proc.df_flights[selected_col]
            
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Non-null", f"{col_data.notna().sum():,}")
            with col2:
                st.metric("Null", f"{col_data.isna().sum():,}")
            with col3:
                st.metric("Unique", f"{col_data.nunique():,}")
            with col4:
                st.metric("Type", str(col_data.dtype))
            
            if pd.api.types.is_numeric_dtype(col_data):
                st.subheader("Distribution")
                fig = px.histogram(col_data.dropna(), nbins=50, title=f"Distribution of {selected_col}")
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.subheader("Top Values")
                value_counts = col_data.value_counts().head(20)
                fig = px.bar(x=value_counts.index.astype(str), y=value_counts.values,
                           title=f"Top 20 values in {selected_col}")
                st.plotly_chart(fig, use_container_width=True)
        
        st.markdown("---")
        
        with st.expander("📋 View Raw Data"):
            st.dataframe(proc.df_flights.head(1000), use_container_width=True, height=400)

# =============================================================================
# TAB 3: FLEET ANALYSIS
# =============================================================================

with tabs[3]:
    st.header("✈️ Fleet Analysis")
    
    if proc.df_flights is None:
        st.warning("⚠️ Load flight data first")
    else:
        st.subheader("Aircraft Utilization")
        
        if 'Tail Number' in proc.df_flights.columns:
            tail_flights = proc.df_flights['Tail Number'].value_counts().head(20)
            
            fig = px.bar(x=tail_flights.index, y=tail_flights.values,
                        labels={'x': 'Tail Number', 'y': 'Flights'},
                        title="Top 20 Aircraft by Flight Count")
            st.plotly_chart(fig, use_container_width=True)
            
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Total Aircraft", proc.df_flights['Tail Number'].nunique())
            with col2:
                st.metric("Avg Flights/Aircraft", f"{tail_flights.mean():.1f}")
            with col3:
                st.metric("Max Flights", tail_flights.max())
        
        st.markdown("---")
        
        if 'Aircraft Type' in proc.df_flights.columns:
            st.subheader("Fleet Composition")
            
            ac_types = proc.df_flights['Aircraft Type'].value_counts()
            
            col1, col2 = st.columns(2)
            
            with col1:
                fig = px.pie(values=ac_types.values, names=ac_types.index, title="Fleet Mix")
                st.plotly_chart(fig, use_container_width=True)
            
            with col2:
                fig = px.bar(x=ac_types.index, y=ac_types.values,
                           labels={'x': 'Aircraft Type', 'y': 'Flights'},
                           title="Flights by Aircraft Type")
                st.plotly_chart(fig, use_container_width=True)

# =============================================================================
# TAB 4: ROUTE NETWORK
# =============================================================================

with tabs[4]:
    st.header("🗺️ Route Network Analysis")
    
    if proc.df_flights is None:
        st.warning("⚠️ Load flight data first")
    else:
        if not hasattr(proc, 'hubs') or not proc.hubs:
            if st.button("🔍 Identify Hub Airports"):
                with st.spinner("Identifying hubs..."):
                    hub_results = proc.identify_hubs(proc.df_flights)
                    st.success(f"✅ Identified {len(proc.hubs)} hubs")
                    st.rerun()
        
        if hasattr(proc, 'hubs') and proc.hubs:
            st.subheader("Hub Airports")
            hub_cols = st.columns(len(proc.hubs))
            for i, hub in enumerate(sorted(proc.hubs)):
                with hub_cols[i]:
                    hub_flights = len(proc.df_flights[
                        (proc.df_flights['Origin Airport'] == hub) |
                        (proc.df_flights['Destination Airport'] == hub)
                    ])
                    st.metric(hub, f"{hub_flights:,} flights")
        
        st.markdown("---")
        
        st.subheader("Top Routes by Volume")
        
        route_flights = proc.df_flights.groupby(
            ['Origin Airport', 'Destination Airport']
        ).size().sort_values(ascending=False).head(20)
        
        route_df = pd.DataFrame({
            'Route': [f"{o}-{d}" for o, d in route_flights.index],
            'Flights': route_flights.values
        })
        
        fig = px.bar(route_df, x='Route', y='Flights', title="Top 20 Routes by Flight Count")
        st.plotly_chart(fig, use_container_width=True)

# =============================================================================
# TAB 5: ECONOMICS
# =============================================================================

with tabs[5]:
    st.header("💰 Economic Analysis")
    
    if proc.df_flights is None:
        st.warning("⚠️ Load flight data first")
    else:
        pricing_initialized = hasattr(proc, 'route_stats_map')
        cost_initialized = hasattr(proc, 'enhanced_faa_costs')
        hubs_identified = hasattr(proc, 'hubs') and proc.hubs is not None
        
        col1, col2, col3 = st.columns(3)
        with col1:
            if hubs_identified:
                st.success(f"✅ Hubs: {len(proc.hubs)}")
            else:
                st.warning("⚠️ Hubs: Not identified")
        with col2:
            if pricing_initialized:
                st.success("✅ Pricing System")
            else:
                st.info("ℹ️ Pricing: Not initialized")
        with col3:
            if cost_initialized:
                st.success("✅ Cost System")
            else:
                st.info("ℹ️ Cost: Not initialized")
        
        st.markdown("---")
        
        st.subheader("🔧 System Initialization")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            if st.button("🗺️ Identify Hubs", disabled=hubs_identified):
                with st.spinner("Identifying hubs..."):
                    try:
                        hub_results = proc.identify_hubs(proc.df_flights)
                        st.success(f"✅ {len(proc.hubs)} hubs")
                        st.rerun()
                    except Exception as e:
                        st.error(f"Error: {e}")
        
        with col2:
            if st.button("💵 Initialize Pricing", disabled=pricing_initialized):
                with st.spinner("Initializing pricing..."):
                    try:
                        proc.initialize_pricing_system()
                        st.success("✅ Pricing ready")
                        st.rerun()
                    except Exception as e:
                        st.error(f"Error: {e}")
        
        with col3:
            cost_disabled = cost_initialized or not hubs_identified
            if not hubs_identified and not cost_initialized:
                st.caption("⚠️ Identify hubs first")
            
            if st.button("💰 Initialize Costs", disabled=cost_disabled):
                with st.spinner("Initializing costs..."):
                    try:
                        proc.initialize_enhanced_cost_system()
                        st.success("✅ Cost system ready")
                        st.rerun()
                    except Exception as e:
                        st.error(f"Error: {e}")
        
        if pricing_initialized:
            st.markdown("---")
            st.subheader("💵 Route Revenue Estimation")
            
            col1, col2, col3 = st.columns(3)
            with col1:
                rev_origin = st.selectbox(
                    "Origin",
                    options=sorted(proc.df_flights['Origin Airport'].dropna().unique()),
                    key='rev_origin'
                )
            with col2:
                rev_dest = st.selectbox(
                    "Destination",
                    options=sorted(proc.df_flights['Destination Airport'].dropna().unique()),
                    key='rev_dest'
                )
            with col3:
                fare_class = st.selectbox("Fare Class", ['Economy', 'Premium Economy', 'Business', 'First'])
            
            if st.button("Calculate Revenue"):
                try:
                    revenue_est = proc.estimate_route_revenue(rev_origin, rev_dest, fare_class)
                    if revenue_est:
                        col1, col2, col3, col4 = st.columns(4)
                        with col1:
                            st.metric("Price", f"${revenue_est['price']:.2f}")
                        with col2:
                            st.metric("Passengers", revenue_est['passengers'])
                        with col3:
                            st.metric("Revenue", f"${revenue_est['revenue']:,.0f}")
                        with col4:
                            st.metric("Load Factor", f"{revenue_est['load_factor']:.1%}")
                except Exception as e:
                    st.error(f"Error: {e}")

# =============================================================================
# TAB 6: OR PREPARATION
# =============================================================================

with tabs[6]:
    st.header("🎯 OR Model Data Preparation")
    
    if proc.df_flights is None:
        st.warning("⚠️ Load flight data first")
    else:
        st.subheader("Export Data for Optimization")
        
        # Route-based export
        st.markdown("### 📊 Route Performance Matrix")
        
        if st.button("Generate Route Matrix"):
            with st.spinner("Generating matrix..."):
                # Create route performance summary
                route_summary = []
                
                for (origin, dest), route_flights in proc.df_flights.groupby(
                    ['Origin Airport', 'Destination Airport']
                ):
                    route_summary.append({
                        'origin': origin,
                        'destination': dest,
                        'flights': len(route_flights),
                        'avg_elapsed_min': route_flights['Scheduled elapsed time (Minutes)'].mean()
                            if 'Scheduled elapsed time (Minutes)' in route_flights.columns else None,
                        'aircraft_count': route_flights['Tail Number'].nunique()
                            if 'Tail Number' in route_flights.columns else None
                    })
                
                route_df = pd.DataFrame(route_summary)
                st.dataframe(route_df, use_container_width=True)
                
                # Download button
                csv = route_df.to_csv(index=False)
                st.download_button(
                    "📥 Download Route Matrix",
                    csv,
                    "route_matrix.csv",
                    "text/csv"
                )
        
        st.markdown("---")
        
        # Aircraft utilization export
        st.markdown("### ✈️ Aircraft Utilization Data")
        
        if st.button("Generate Aircraft Utilization"):
            if 'Tail Number' in proc.df_flights.columns:
                aircraft_util = []
                
                for tail in proc.df_flights['Tail Number'].dropna().unique():
                    tail_data = proc.df_flights[proc.df_flights['Tail Number'] == tail]
                    
                    aircraft_util.append({
                        'tail_number': tail,
                        'flights': len(tail_data),
                        'unique_routes': tail_data.groupby(
                            ['Origin Airport', 'Destination Airport']
                        ).ngroups,
                        'avg_flights_per_day': len(tail_data) / 92  # Q3 = ~92 days
                    })
                
                util_df = pd.DataFrame(aircraft_util)
                st.dataframe(util_df, use_container_width=True)
                
                csv = util_df.to_csv(index=False)
                st.download_button(
                    "📥 Download Aircraft Utilization",
                    csv,
                    "aircraft_utilization.csv",
                    "text/csv"
                )
        
        st.markdown("---")
        
        # Optimization readiness check
        st.subheader("✅ Optimization Readiness")
        
        checks = []
        checks.append(("Flight Data", proc.df_flights is not None and not proc.df_flights.empty))
        checks.append(("Hubs Identified", hasattr(proc, 'hubs') and proc.hubs))
        checks.append(("Pricing System", hasattr(proc, 'route_stats_map')))
        checks.append(("Cost System", hasattr(proc, 'enhanced_faa_costs')))
        checks.append(("Optimization Module", OPTIMIZATION_AVAILABLE))
        
        for check_name, status in checks:
            if status:
                st.success(f"✅ {check_name}")
            else:
                st.warning(f"⚠️ {check_name}")
        
        if all(status for _, status in checks):
            st.success("🎉 System ready for optimization!")
            st.info("Use the fleet_optimization.py module to create and solve optimization problems.")
        else:
            st.warning("Complete the missing steps to enable optimization")

# =============================================================================
# TAB 7: OPTIMIZATION
# =============================================================================

with tabs[7]:
    st.header("🚀 Fleet Optimization")
    
    if not st.session_state.processor or st.session_state.processor.df_flights is None:
        st.warning("⚠️ Load flight data first")
        st.info("""
        ### Optimization Workflow:
        1. **Setup Problem** - Define optimization problem
        2. **Configure Parameters** - Set objectives and constraints
        3. **Solve** - Run optimization (Gurobi or heuristic)
        4. **Analyze Results** - View solution and metrics
        """)
    elif not OPTIMIZATION_AVAILABLE:
        st.error("⚠️ Optimization module not available")
        st.info("Make sure fleet_optimization.py is in your path")
    else:
        proc = st.session_state.processor
        
        # Solver availability status
        col1, col2 = st.columns(2)
        with col1:
            if GUROBI_AVAILABLE:
                st.success("✅ Gurobi Available")
            else:
                st.warning("⚠️ Gurobi Not Installed")
                st.caption("pip install gurobipy")
        with col2:
            st.info("ℹ️ Heuristic Solvers Available")
        
        st.markdown("---")
        
        # Problem setup section
        st.subheader("📋 Problem Setup")
        
        col1, col2 = st.columns(2)
        
        with col1:
            problem_type = st.selectbox(
                "Optimization Problem Type",
                options=[
                    "Fleet Assignment",
                    "Network Design",
                    "Route Profitability"
                ]
            )
        
        with col2:
            horizon_days = st.number_input(
                "Planning Horizon (days)",
                min_value=1,
                max_value=365,
                value=30
            )
        
        # Date range selection
        if 'Date' in proc.df_flights.columns:
            proc.df_flights['Date'] = pd.to_datetime(proc.df_flights['Date'])
            min_date = proc.df_flights['Date'].min()
            max_date = proc.df_flights['Date'].max()
            
            col1, col2 = st.columns(2)
            with col1:
                start_date = st.date_input(
                    "Start Date",
                    value=min_date,
                    min_value=min_date,
                    max_value=max_date
                )
            with col2:
                end_date = st.date_input(
                    "End Date",
                    value=min(min_date + timedelta(days=horizon_days), max_date),
                    min_value=min_date,
                    max_value=max_date
                )
        
        st.markdown("---")
        
        # Problem configuration
        st.subheader("⚙️ Problem Configuration")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            weight_cost = st.slider("Cost Weight", 0.0, 1.0, 0.6, 0.1)
        with col2:
            weight_revenue = st.slider("Revenue Weight", 0.0, 1.0, 0.3, 0.1)
        with col3:
            weight_util = st.slider("Utilization Weight", 0.0, 1.0, 0.1, 0.1)
        
        # Normalize weights
        total_weight = weight_cost + weight_revenue + weight_util
        if total_weight > 0:
            weight_cost /= total_weight
            weight_revenue /= total_weight
            weight_util /= total_weight
        
        st.caption(f"Normalized weights: Cost={weight_cost:.2f}, Revenue={weight_revenue:.2f}, Util={weight_util:.2f}")
        
        st.markdown("---")
        
        # Create problem button
        if st.button("🎯 Create Optimization Problem", type="primary"):
            with st.spinner("Setting up optimization problem..."):
                try:
                    # Filter flights by date range
                    mask = (proc.df_flights['Date'] >= pd.to_datetime(start_date)) & \
                           (proc.df_flights['Date'] <= pd.to_datetime(end_date))
                    problem_flights = proc.df_flights[mask].copy()
                    
                    # Create fleet data
                    if hasattr(proc, 'aircraft_capacity_map') and proc.aircraft_capacity_map:
                        fleet_data = []
                        for tail, capacity in proc.aircraft_capacity_map.items():
                            fleet_data.append({
                                'tail_number': tail,
                                'seating_capacity': capacity,
                                'available': True
                            })
                        fleet_df = pd.DataFrame(fleet_data)
                    else:
                        fleet_df = pd.DataFrame()
                    
                    # Create problem using OptimizationProblem class
                    problem_id = f"prob_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
                    problem = OptimizationProblem(
                        problem_id=problem_id,
                        problem_type=problem_type.lower().replace(' ', '_'),
                        flights=problem_flights,
                        fleet=fleet_df,
                        horizon_days=horizon_days,
                        start_date=datetime.combine(start_date, datetime.min.time()),
                        end_date=datetime.combine(end_date, datetime.min.time()),
                        objective_weights={
                            'cost': weight_cost,
                            'revenue': weight_revenue,
                            'utilization': weight_util
                        }
                    )
                    
                    # Store problem
                    st.session_state.optimization_problems[problem_id] = problem
                    st.session_state.current_problem = problem_id
                    
                    st.success(f"✅ Problem created: {problem_id}")
                    summary = problem.get_problem_summary()
                    st.success(f"Flights: {summary['flights']:,}, Routes: {summary['routes']}, Aircraft: {summary['aircraft']}")
                    st.rerun()
                    
                except Exception as e:
                    st.error(f"Error creating problem: {e}")
                    import traceback
                    st.code(traceback.format_exc())
        
        # Show existing problems
        if st.session_state.optimization_problems:
            st.markdown("---")
            st.subheader("📚 Existing Problems")
            
            for problem_id, problem in st.session_state.optimization_problems.items():
                with st.expander(f"📋 {problem_id}"):
                    summary = problem.get_problem_summary()
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.metric("Flights", summary['flights'])
                    with col2:
                        st.metric("Routes", summary['routes'])
                    with col3:
                        st.metric("Aircraft Types", summary['aircraft'])
                    
                    st.caption(f"Date range: {summary['date_range']}")
                    st.caption(f"Objective weights: Cost={summary['objective_weights']['cost']:.2f}, "
                             f"Revenue={summary['objective_weights']['revenue']:.2f}, "
                             f"Util={summary['objective_weights']['utilization']:.2f}")
                    
                    col1, col2 = st.columns(2)
                    with col1:
                        if st.button(f"🎯 Select & Solve", key=f"solve_{problem_id}"):
                            st.session_state.current_problem = problem_id
                            st.info("Problem selected. Configure solver below.")
                    with col2:
                        if st.button(f"🗑️ Delete", key=f"del_{problem_id}"):
                            del st.session_state.optimization_problems[problem_id]
                            if st.session_state.current_problem == problem_id:
                                st.session_state.current_problem = None
                            st.rerun()
        
        # Solver section
        if st.session_state.current_problem:
            st.markdown("---")
            st.subheader("🔧 Solve Optimization Problem")
            
            problem = st.session_state.optimization_problems[st.session_state.current_problem]
            st.info(f"Current Problem: {st.session_state.current_problem}")
            
            col1, col2 = st.columns(2)
            
            with col1:
                if GUROBI_AVAILABLE:
                    solver_type = st.selectbox(
                        "Solver",
                        options=["Gurobi MIP", "Greedy Heuristic", "Local Search"]
                    )
                else:
                    solver_type = st.selectbox(
                        "Solver",
                        options=["Greedy Heuristic", "Local Search"]
                    )
                    st.caption("Install Gurobi for MIP solver")
            
            with col2:
                time_limit = st.number_input(
                    "Time Limit (seconds)",
                    min_value=1,
                    max_value=3600,
                    value=60
                )
            
            if st.button("▶️ Solve", type="primary"):
                with st.spinner(f"Solving with {solver_type}..."):
                    try:
                        # Initialize optimizer if not already done
                        if st.session_state.optimizer is None:
                            st.session_state.optimizer = FleetOptimizer()
                        
                        optimizer = st.session_state.optimizer
                        
                        # Solve based on solver type
                        if solver_type == "Gurobi MIP" and GUROBI_AVAILABLE:
                            solution = optimizer.solve(problem, solver="gurobi", time_limit=time_limit)
                        elif solver_type == "Local Search":
                            solution = optimizer.solve(problem, solver="local_search", max_iterations=100)
                        else:  # Greedy Heuristic
                            solution = optimizer.solve(problem, solver="greedy")
                        
                        # Store solution
                        st.session_state.optimization_solutions[solution.solution_id] = solution
                        st.session_state.current_solution = solution.solution_id
                        
                        st.success(f"✅ Solution found: {solution.solution_id}")
                        summary = solution.get_solution_summary()
                        st.success(f"Status: {summary['status']}, "
                                 f"Flights assigned: {summary['flights_assigned']}, "
                                 f"Time: {summary['solve_time']}")
                        
                    except Exception as e:
                        st.error(f"Solver error: {e}")
                        import traceback
                        st.code(traceback.format_exc())

# =============================================================================
# TAB 8: SOLUTION ANALYSIS
# =============================================================================

with tabs[8]:
    st.header("📈 Solution Analysis")
    
    if not st.session_state.optimization_solutions:
        st.info("""
        ### No Solutions Yet
        
        Create and solve an optimization problem in the **Optimization** tab first.
        
        **Available Analyses:**
        - Solution comparison
        - Assignment visualization
        - Cost breakdown
        - Utilization metrics
        - Route coverage
        - Daily timeline
        """)
    else:
        # Solution selector
        solution_ids = list(st.session_state.optimization_solutions.keys())
        selected_solution_id = st.selectbox(
            "Select Solution",
            options=solution_ids,
            index=solution_ids.index(st.session_state.current_solution) if st.session_state.current_solution in solution_ids else 0
        )
        
        solution = st.session_state.optimization_solutions[selected_solution_id]
        
        # Solution summary
        st.subheader("📊 Solution Summary")
        
        summary = solution.get_solution_summary()
        
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Status", summary['status'])
        with col2:
            st.metric("Solve Time", summary['solve_time'])
        with col3:
            st.metric("Flights Assigned", summary['flights_assigned'])
        with col4:
            st.metric("Objective Value", summary['objective_value'])
        
        st.markdown("---")
        
        # Assignment table
        if not solution.assignments.empty:
            st.subheader("✈️ Flight Assignments")
            
            st.dataframe(
                solution.assignments.head(100),
                use_container_width=True,
                height=300
            )
            
            # Download assignments
            csv = solution.assignments.to_csv(index=False)
            st.download_button(
                "📥 Download Assignments",
                csv,
                f"{selected_solution_id}_assignments.csv",
                "text/csv"
            )
            
            st.markdown("---")
            
            # Aircraft utilization
            st.subheader("📊 Aircraft Utilization")
            
            if 'tail_number' in solution.assignments.columns:
                util = solution.assignments['tail_number'].value_counts().head(20)
                
                fig = px.bar(
                    x=util.index,
                    y=util.values,
                    labels={'x': 'Tail Number', 'y': 'Flights Assigned'},
                    title="Top 20 Aircraft by Flights Assigned"
                )
                st.plotly_chart(fig, use_container_width=True)
            
            st.markdown("---")
            
            # Route analysis
            if 'origin' in solution.assignments.columns and 'destination' in solution.assignments.columns:
                st.subheader("🗺️ Route Coverage")
                
                solution.assignments['route'] = solution.assignments['origin'] + '-' + solution.assignments['destination']
                route_counts = solution.assignments['route'].value_counts().head(20)
                
                fig = px.bar(
                    x=route_counts.index,
                    y=route_counts.values,
                    labels={'x': 'Route', 'y': 'Flights'},
                    title="Top 20 Routes in Solution"
                )
                st.plotly_chart(fig, use_container_width=True)
            
            st.markdown("---")
            
            # Timeline view
            if 'date' in solution.assignments.columns:
                st.subheader("📅 Daily Assignment Timeline")
                
                solution.assignments['date'] = pd.to_datetime(solution.assignments['date'])
                daily = solution.assignments.groupby(solution.assignments['date'].dt.date).size().reset_index()
                daily.columns = ['date', 'flights']
                
                fig = px.line(
                    daily,
                    x='date',
                    y='flights',
                    title="Flights Assigned per Day",
                    markers=True
                )
                st.plotly_chart(fig, use_container_width=True)
        
        # Solution comparison
        if len(st.session_state.optimization_solutions) > 1:
            st.markdown("---")
            st.subheader("⚖️ Solution Comparison")
            
            comparison_data = []
            for sol_id, sol in st.session_state.optimization_solutions.items():
                summary = sol.get_solution_summary()
                comparison_data.append({
                    'Solution ID': sol_id,
                    'Solver': sol.solver_type,
                    'Status': summary['status'],
                    'Solve Time': sol.solve_time_seconds,
                    'Flights': summary['flights_assigned'],
                    'Objective': sol.objective_value
                })
            
            comparison_df = pd.DataFrame(comparison_data)
            st.dataframe(comparison_df, use_container_width=True)



# ============================================================================
# TAB 9: NETWORK VISUALIZATION 
# ============================================================================

with tabs[9]:  # Network Viz tab
    st.header("🌐 Network Visualization")
    
    if not st.session_state.processor or st.session_state.processor.df_flights is None:
        st.warning("⚠️ Load flight data first")
        st.info("""
        ### Network Analysis Features:
        - **Hub Network**: Visualize hub-to-hub connections
        - **Origin Network**: Show all destinations from a specific airport
        - **Interactive Graph**: Powered by NetworkX and Plotly
        - **Connection Metrics**: Flight counts, degrees, network statistics
        """)
    else:
        proc = st.session_state.processor
        
        # Network type selection
        viz_type = st.radio(
            "Visualization Type",
            options=["Origin to Destinations", "Hub Network", "Custom Route"],
            horizontal=True
        )
        
        st.markdown("---")
        
        # Option 1: Origin to Destinations
        if viz_type == "Origin to Destinations":
            st.subheader("🛫 Origin Airport Network")
            
            col1, col2 = st.columns([1, 2])
            
            with col1:
                # Get all airports (filter out NaN values)
                origins = proc.df_flights['Origin Airport'].dropna().unique()
                destinations_all = proc.df_flights['Destination Airport'].dropna().unique()
                all_airports = sorted(set(list(origins) + list(destinations_all)))
                
                origin = st.selectbox(
                    "Select Origin Airport",
                    options=all_airports,
                    index=all_airports.index('ATL') if 'ATL' in all_airports else 0
                )
                
                # Get destinations from this origin (filter NaN)
                possible_dests = proc.df_flights[
                    proc.df_flights['Origin Airport'] == origin
                ]['Destination Airport'].dropna().unique()
                
                st.metric("Connected Destinations", len(possible_dests))
                
                # Filter options
                show_hubs_only = st.checkbox("Show Hub Connections Only", value=True)
                
                if show_hubs_only and hasattr(proc, 'hubs') and proc.hubs:
                    destinations = [d for d in possible_dests if d in proc.hubs]
                    st.caption(f"Showing {len(destinations)} hub destinations")
                else:
                    # Allow selection of destinations
                    num_show = st.slider(
                        "Number of destinations to show",
                        min_value=1,
                        max_value=len(possible_dests),  # Changed from min(len(possible_dests), 50)
                        value=min(10, len(possible_dests))
                    )
                    
                    # Get top destinations by flight count
                    dest_counts = proc.df_flights[
                        proc.df_flights['Origin Airport'] == origin
                    ]['Destination Airport'].value_counts()
                    
                    destinations = dest_counts.head(num_show).index.tolist()
            
            with col2:
                if len(destinations) > 0:
                    # Create network visualization
                    hubs = getattr(proc, 'hubs', set())
                    fig = create_network_from_origin(
                        proc.df_flights,
                        origin,
                        destinations,
                        hubs
                    )
                    st.plotly_chart(fig, use_container_width=True)
                    
                    # Network statistics
                    st.subheader("📊 Network Statistics")
                    col_a, col_b, col_c = st.columns(3)
                    
                    total_flights = len(proc.df_flights[
                        (proc.df_flights['Origin Airport'] == origin) &
                        (proc.df_flights['Destination Airport'].isin(destinations))
                    ])
                    
                    with col_a:
                        st.metric("Total Flights", f"{total_flights:,}")
                    with col_b:
                        st.metric("Destinations", len(destinations))
                    with col_c:
                        avg_flights = total_flights / len(destinations) if destinations else 0
                        st.metric("Avg Flights/Route", f"{avg_flights:.1f}")
                else:
                    st.warning(f"No destinations found from {origin}")
        
        # Option 2: Hub Network
        elif viz_type == "Hub Network":
            st.subheader("🏢 Hub-to-Hub Network")
            
            if not hasattr(proc, 'hubs') or not proc.hubs:
                st.error("⚠️ No hubs identified. Run hub identification first.")
                if st.button("🔍 Identify Hubs Now"):
                    with st.spinner("Identifying hubs..."):
                        hub_results = proc.identify_hubs(proc.df_flights)
                        st.success(f"✅ Identified {len(proc.hubs)} hubs")
                        st.rerun()
            else:
                col1, col2 = st.columns([1, 2])
                
                with col1:
                    st.write(f"**Identified Hubs:** {len(proc.hubs)}")
                    for hub in sorted(proc.hubs):
                        st.write(f"• {hub}")
                    
                    st.markdown("---")
                    
                    highlight_hub = st.selectbox(
                        "Highlight Hub",
                        options=['All'] + sorted(list(proc.hubs))
                    )
                    
                    layout_type = st.radio(
                        "Layout Style",
                        options=['Shell', 'Circular', 'Spring'],
                        horizontal=True
                    )
                
                with col2:
                    # Build hub network
                    hub_flights = proc.df_flights[
                        proc.df_flights['Origin Airport'].isin(proc.hubs) &
                        proc.df_flights['Destination Airport'].isin(proc.hubs)
                    ]
                    
                    if len(hub_flights) > 0:
                        selected = None if highlight_hub == 'All' else highlight_hub
                        
                        # Create visualization
                        fig = create_network_from_origin(
                            hub_flights,
                            selected or list(proc.hubs)[0],
                            [h for h in proc.hubs if h != selected],
                            proc.hubs
                        )
                        
                        # Update title
                        title_text = "Hub-to-Hub Network"
                        if selected:
                            title_text = f"Hub Network: {selected} Connections"
                        
                        fig.update_layout(
                            title=dict(
                                text=title_text,
                                font=dict(size=16, family='Arial, sans-serif')
                            )
                        )
                        
                        st.plotly_chart(fig, use_container_width=True)
                        
                        # Hub network stats
                        st.subheader("📊 Hub Network Metrics")
                        
                        route_counts = hub_flights.groupby(
                            ['Origin Airport', 'Destination Airport']
                        ).size().reset_index(name='flights')
                        
                        col_a, col_b, col_c = st.columns(3)
                        with col_a:
                            st.metric("Hub-Hub Flights", f"{len(hub_flights):,}")
                        with col_b:
                            st.metric("Hub-Hub Routes", len(route_counts))
                        with col_c:
                            avg = len(hub_flights) / len(route_counts) if len(route_counts) > 0 else 0
                            st.metric("Avg Flights/Route", f"{avg:.1f}")
                        
                        # Top hub routes
                        st.subheader("🔝 Top Hub Routes")
                        top_routes = route_counts.nlargest(10, 'flights')
                        for idx, row in top_routes.iterrows():
                            st.write(f"{row['Origin Airport']} → {row['Destination Airport']}: {row['flights']} flights")
                    else:
                        st.warning("No hub-to-hub flights found")
        
        # Option 3: Custom Route
        # Option 3: Custom Route
        else:  # Custom Route
            st.subheader("🎯 Custom Route Visualization")
            
            # Get all airports (filter out NaN values) - MOVED BEFORE col1, col2
            origins = proc.df_flights['Origin Airport'].dropna().unique()
            destinations_all = proc.df_flights['Destination Airport'].dropna().unique()
            all_airports = sorted(set(list(origins) + list(destinations_all)))
            
            col1, col2 = st.columns(2)
            
            with col1:
                custom_origins = st.multiselect(
                    "Select Origin Airports",
                    options=all_airports,
                    default=['ATL'] if 'ATL' in all_airports else [all_airports[0]]
                )
            
            with col2:
                custom_dests = st.multiselect(
                    "Select Destination Airports",
                    options=all_airports,
                    default=['JFK', 'LAX'] if 'JFK' in all_airports else [all_airports[1], all_airports[2]]
                )
            
            if custom_origins and custom_dests:
                # Build custom network
                custom_graph_data = []
                
                for origin in custom_origins:
                    for dest in custom_dests:
                        flights = proc.df_flights[
                            (proc.df_flights['Origin Airport'] == origin) &
                            (proc.df_flights['Destination Airport'] == dest)
                        ]
                        if len(flights) > 0:
                            custom_graph_data.append({
                                'origin': origin,
                                'dest': dest,
                                'flights': len(flights)
                            })
                
                if custom_graph_data:
                    # Create visualization for first origin
                    hubs = getattr(proc, 'hubs', set())
                    fig = create_network_from_origin(
                        proc.df_flights,
                        custom_origins[0],
                        custom_dests,
                        hubs
                    )
                    
                    fig.update_layout(
                        title=dict(
                            text=f"Custom Network: {len(custom_origins)} origins → {len(custom_dests)} destinations",
                            font=dict(size=16, family='Arial, sans-serif')
                        )
                    )
                    
                    st.plotly_chart(fig, use_container_width=True)
                    
                    # Show route table
                    st.subheader("📋 Route Details")
                    route_df = pd.DataFrame(custom_graph_data)
                    st.dataframe(
                        route_df.sort_values('flights', ascending=False),
                        use_container_width=True
                    )
                else:
                    st.warning("No flights found for selected routes")
            else:
                st.info("Select origins and destinations to visualize custom network")

# =============================================================================
# FOOTER
# =============================================================================

st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #666;'>
    Fleet Optimization OR Planning Dashboard | Built with Streamlit<br>
    Data-driven optimization for airline operations
</div>
""", unsafe_allow_html=True)