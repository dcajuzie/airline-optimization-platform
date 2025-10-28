# System Architecture

## Overview
The Airline OR Platform follows a modular architecture with clear separation of concerns.

## Components

### 1. Data Layer
- **AirlineDataProcessor**: ETL pipeline with S3 integration
- Parallel data loading (8 threads)
- Data validation and cleansing

### 2. Optimization Engine
- **FleetOptimizer**: Main optimization interface
- **FleetAssignmentSolver**: MIP/heuristic solvers
- Solution storage and retrieval

### 3. Analytics Layer
- Demand forecasting
- Cost analysis (FAA-compliant)
- Emissions tracking
- Network analysis

### 4. Presentation Layer
- Streamlit dashboard
- AI-powered queries
- Interactive visualizations

## Data Flow
```
S3 → Processor → Problem → Solver → Solution → Dashboard
```

## Technologies
- **Python 3.9+**: Core language
- **Gurobi**: MIP solver
- **NetworkX**: Network analysis
- **Streamlit**: UI framework
- **Plotly**: Visualizations
