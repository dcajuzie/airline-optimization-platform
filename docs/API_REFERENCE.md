# API Reference

## FleetOptimizer

### create_problem()
```python
problem = optimizer.create_problem(
    processor,
    start_date,
    end_date,
    problem_type='fleet_assignment'
)
```

### solve()
```python
solution = optimizer.solve(
    problem,
    solver='gurobi',  # or 'greedy', 'local_search'
    time_limit=300
)
```

### save_solution()
```python
solution_id = optimizer.save_solution(solution)
```

## AirlineDataProcessor

### load_operational_flights_df()
```python
df = processor.load_operational_flights_df(max_workers=8)
```

### identify_hubs()
```python
hubs = processor.identify_hubs(df_flights)
```

## NetworkVisualizer

### create_plotly_network()
```python
fig = viz.create_plotly_network(
    origin='ATL',
    destinations=['JFK', 'LAX'],
    layout_type='shell'
)
```
