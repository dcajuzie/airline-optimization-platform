# Optimization Algorithms

## Fleet Assignment Problem

### Mathematical Formulation
```
Minimize: Σ cost[f,a] × x[f,a]

Subject to:
  Σ x[f,a] = 1  ∀f  (each flight assigned once)
  turnaround[a] ≥ min_turnaround
  capacity[a] ≥ demand[f]
```

### Solvers

#### 1. Gurobi MIP
- Optimal solution
- Time: O(exponential) worst case
- Gap: 0% (optimal)

#### 2. Greedy Heuristic
- Time: O(n × m) where n=flights, m=aircraft
- Gap: ~6% from optimal
- Speed: 95% faster than MIP

#### 3. Local Search
- Improvement heuristic
- Time: O(iterations × n)
- Gap: ~2% from optimal

## Network Design
Hub-and-spoke network optimization using graph algorithms.
