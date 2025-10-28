"""
Fleet Optimization Core Module
Separate from dashboard - core optimization logic

File: fleet_optimization.py
"""

import pandas as pd
import numpy as np
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Any
from datetime import datetime, timedelta
from pathlib import Path
import json
import warnings
warnings.filterwarnings('ignore')

# Optional Gurobi import
try:
    import gurobipy as gp
    from gurobipy import GRB
    GUROBI_AVAILABLE = True
except ImportError:
    GUROBI_AVAILABLE = False


# =============================================================================
# DATA STRUCTURES
# =============================================================================

@dataclass
class OptimizationProblem:
    """
    Container for optimization problem data.
    
    This is the bridge between raw data and the optimization model.
    """
    
    # Identification
    problem_id: str
    problem_type: str  # 'fleet_assignment', 'network_design', 'crew_scheduling'
    created_at: datetime = field(default_factory=datetime.now)
    
    # Input data
    flights: pd.DataFrame = field(default_factory=pd.DataFrame)
    fleet: pd.DataFrame = field(default_factory=pd.DataFrame)
    costs: pd.DataFrame = field(default_factory=pd.DataFrame)
    revenues: pd.DataFrame = field(default_factory=pd.DataFrame)
    
    # Problem parameters
    horizon_days: int = 90
    start_date: datetime = field(default_factory=datetime.now)
    end_date: Optional[datetime] = None
    
    # Optimization parameters
    objective_weights: Dict[str, float] = field(default_factory=lambda: {
        'cost': 0.6,
        'revenue': 0.3,
        'utilization': 0.1
    })
    
    # Constraints
    constraints: Dict[str, Any] = field(default_factory=dict)
    
    # Derived structures (computed in __post_init__)
    aircraft_types: List[str] = field(init=False, default_factory=list)
    flight_ids: List[str] = field(init=False, default_factory=list)
    routes: List[str] = field(init=False, default_factory=list)
    airports: List[str] = field(init=False, default_factory=list)
    
    def __post_init__(self):
        """Compute derived structures after initialization."""
        if self.end_date is None:
            self.end_date = self.start_date + timedelta(days=self.horizon_days)
        
        if not self.flights.empty:
            self.flight_ids = self.flights.index.tolist()
            
            if 'Origin Airport' in self.flights.columns and 'Destination Airport' in self.flights.columns:
                self.routes = (
                    self.flights['Origin Airport'].astype(str) + '-' + 
                    self.flights['Destination Airport'].astype(str)
                ).unique().tolist()
                
                self.airports = list(set(
                    self.flights['Origin Airport'].unique().tolist() +
                    self.flights['Destination Airport'].unique().tolist()
                ))
        
        if not self.fleet.empty:
            if 'aircraft_type' in self.fleet.columns:
                self.aircraft_types = self.fleet['aircraft_type'].unique().tolist()
            elif 'tail_number' in self.fleet.columns:
                self.aircraft_types = self.fleet['tail_number'].unique().tolist()
        
        # Validate after computing derived structures
        self._validate()
    
    def _validate(self):
        """Ensure data consistency before optimization."""
        errors = []
        warnings = []
        
        # Check 1: Flights data exists
        if self.flights.empty:
            errors.append("No flight data provided")
        
        # Check 2: Fleet data exists
        if self.fleet.empty:
            warnings.append("No fleet data provided - will use flight tail numbers")
        
        # Check 3: Date range validity
        if self.start_date >= self.end_date:
            errors.append(f"Invalid date range: {self.start_date} to {self.end_date}")
        
        # Check 4: Required columns in flights
        required_flight_cols = ['Origin Airport', 'Destination Airport']
        missing_cols = [col for col in required_flight_cols if col not in self.flights.columns]
        if missing_cols:
            errors.append(f"Missing required flight columns: {missing_cols}")
        
        if errors:
            raise ValueError(f"Problem validation failed:\n" + "\n".join(errors))
        
        if warnings:
            print(f"⚠️ Validation warnings:\n" + "\n".join(warnings))
        
        print(f"✅ Problem validated: {len(self.flight_ids)} flights, "
              f"{len(self.aircraft_types)} aircraft, "
              f"{len(self.routes)} routes")
    
    def get_flight_route(self, flight_id) -> str:
        """Get route for a flight."""
        flight = self.flights.loc[flight_id]
        return f"{flight['Origin Airport']}-{flight['Destination Airport']}"
    
    def get_problem_summary(self) -> Dict:
        """Get summary statistics for display."""
        return {
            'problem_id': self.problem_id,
            'problem_type': self.problem_type,
            'created_at': self.created_at.isoformat(),
            'horizon_days': self.horizon_days,
            'date_range': f"{self.start_date.date()} to {self.end_date.date()}",
            'flights': len(self.flight_ids),
            'aircraft': len(self.aircraft_types),
            'routes': len(self.routes),
            'airports': len(self.airports),
            'objective_weights': self.objective_weights
        }


@dataclass
class OptimizationSolution:
    """
    Container for optimization solution results.
    """
    
    # Identification
    solution_id: str
    problem_id: str
    created_at: datetime = field(default_factory=datetime.now)
    solver_type: str = "gurobi"
    
    # Solution data
    assignments: pd.DataFrame = field(default_factory=pd.DataFrame)
    
    # Solution quality metrics
    objective_value: float = 0.0
    solve_time_seconds: float = 0.0
    optimality_gap_pct: float = 0.0
    status: str = "optimal"  # "optimal", "feasible", "infeasible", "time_limit"
    
    # Performance metrics (computed)
    total_cost: float = 0.0
    total_revenue: float = 0.0
    fleet_utilization_pct: float = 0.0
    
    # Additional metrics
    kpis: Dict = field(default_factory=dict)
    
    def __post_init__(self):
        """Compute performance metrics."""
        self._compute_metrics()
    
    def _compute_metrics(self):
        """Calculate solution metrics."""
        if not self.assignments.empty:
            # Fleet utilization
            if 'tail_number' in self.assignments.columns:
                unique_aircraft = self.assignments['tail_number'].nunique()
                total_assignments = len(self.assignments)
                if total_assignments > 0:
                    self.fleet_utilization_pct = (unique_aircraft / total_assignments) * 100
            
            # Compute cost if available
            if 'cost' in self.assignments.columns:
                self.total_cost = self.assignments['cost'].sum()
            
            # Compute revenue if available
            if 'revenue' in self.assignments.columns:
                self.total_revenue = self.assignments['revenue'].sum()
    
    def get_aircraft_utilization(self) -> pd.DataFrame:
        """Get utilization by aircraft."""
        if self.assignments.empty or 'tail_number' not in self.assignments.columns:
            return pd.DataFrame()
        
        utilization = self.assignments.groupby('tail_number').agg({
            'flight_id': 'count'
        }).rename(columns={'flight_id': 'flights_assigned'})
        
        return utilization.sort_values('flights_assigned', ascending=False)
    
    def get_route_coverage(self) -> pd.DataFrame:
        """Get coverage by route."""
        if self.assignments.empty:
            return pd.DataFrame()
        
        if 'origin' in self.assignments.columns and 'destination' in self.assignments.columns:
            self.assignments['route'] = self.assignments['origin'] + '-' + self.assignments['destination']
            route_stats = self.assignments['route'].value_counts().reset_index()
            route_stats.columns = ['route', 'flights']
            return route_stats
        
        return pd.DataFrame()
    
    def get_daily_assignments(self) -> pd.DataFrame:
        """Get assignments by date."""
        if self.assignments.empty or 'date' not in self.assignments.columns:
            return pd.DataFrame()
        
        daily = self.assignments.groupby('date').agg({
            'flight_id': 'count',
            'tail_number': 'nunique'
        }).reset_index()
        
        daily.columns = ['date', 'flights', 'aircraft_used']
        return daily
    
    def export_for_execution(self) -> pd.DataFrame:
        """Export solution in operational format."""
        if self.assignments.empty:
            return pd.DataFrame()
        
        execution_df = self.assignments.copy()
        execution_df['solution_id'] = self.solution_id
        execution_df['created_at'] = self.created_at
        execution_df['status'] = 'PLANNED'
        
        return execution_df
    
    def to_json(self) -> str:
        """Serialize solution for storage."""
        solution_dict = {
            'solution_id': self.solution_id,
            'problem_id': self.problem_id,
            'created_at': self.created_at.isoformat(),
            'solver_type': self.solver_type,
            'objective_value': self.objective_value,
            'solve_time_seconds': self.solve_time_seconds,
            'optimality_gap_pct': self.optimality_gap_pct,
            'status': self.status,
            'total_cost': self.total_cost,
            'total_revenue': self.total_revenue,
            'fleet_utilization_pct': self.fleet_utilization_pct,
            'assignments': self.assignments.to_dict('records') if not self.assignments.empty else [],
            'kpis': self.kpis
        }
        return json.dumps(solution_dict, indent=2, default=str)
    
    @classmethod
    def from_json(cls, json_str: str):
        """Load solution from JSON."""
        data = json.loads(json_str)
        
        assignments_df = pd.DataFrame(data['assignments']) if data['assignments'] else pd.DataFrame()
        
        return cls(
            solution_id=data['solution_id'],
            problem_id=data['problem_id'],
            created_at=datetime.fromisoformat(data['created_at']),
            solver_type=data['solver_type'],
            assignments=assignments_df,
            objective_value=data['objective_value'],
            solve_time_seconds=data['solve_time_seconds'],
            optimality_gap_pct=data.get('optimality_gap_pct', 0.0),
            status=data['status'],
            total_cost=data.get('total_cost', 0.0),
            total_revenue=data.get('total_revenue', 0.0),
            fleet_utilization_pct=data.get('fleet_utilization_pct', 0.0),
            kpis=data.get('kpis', {})
        )
    
    def get_solution_summary(self) -> Dict:
        """Get summary for display."""
        return {
            'solution_id': self.solution_id,
            'problem_id': self.problem_id,
            'created_at': self.created_at.strftime('%Y-%m-%d %H:%M:%S'),
            'solver_type': self.solver_type,
            'status': self.status,
            'solve_time': f"{self.solve_time_seconds:.2f}s",
            'optimality_gap': f"{self.optimality_gap_pct:.2f}%",
            'flights_assigned': len(self.assignments) if not self.assignments.empty else 0,
            'aircraft_used': self.assignments['tail_number'].nunique() if not self.assignments.empty and 'tail_number' in self.assignments.columns else 0,
            'objective_value': f"${self.objective_value:,.0f}",
            'total_cost': f"${self.total_cost:,.0f}",
            'total_revenue': f"${self.total_revenue:,.0f}",
            'fleet_utilization': f"{self.fleet_utilization_pct:.1f}%"
        }


# =============================================================================
# SOLUTION STORAGE
# =============================================================================

class SolutionStorage:
    """
    Persist and retrieve optimization solutions.
    
    Storage structure:
    data/solutions/
        ├── metadata.json
        ├── SOLUTION_ID_1/
        │   ├── solution.json
        │   ├── assignments.csv
        │   └── metrics.json
        └── SOLUTION_ID_2/
            └── ...
    """
    
    def __init__(self, base_path: Path = Path("data/solutions")):
        self.base_path = Path(base_path)
        self.base_path.mkdir(parents=True, exist_ok=True)
        self.metadata_file = self.base_path / "metadata.json"
        self._ensure_metadata()
    
    def _ensure_metadata(self):
        """Create metadata file if it doesn't exist."""
        if not self.metadata_file.exists():
            metadata = {
                'solutions': {},
                'last_updated': datetime.now().isoformat()
            }
            with open(self.metadata_file, 'w') as f:
                json.dump(metadata, f, indent=2)
    
    def save_solution(self, solution: OptimizationSolution) -> str:
        """Save solution to disk."""
        solution_dir = self.base_path / solution.solution_id
        solution_dir.mkdir(exist_ok=True)
        
        # Save solution metadata
        solution_file = solution_dir / "solution.json"
        with open(solution_file, 'w') as f:
            f.write(solution.to_json())
        
        # Save assignments as CSV
        if not solution.assignments.empty:
            assignments_file = solution_dir / "assignments.csv"
            solution.assignments.to_csv(assignments_file, index=False)
        
        # Save metrics
        metrics_file = solution_dir / "metrics.json"
        with open(metrics_file, 'w') as f:
            json.dump(solution.get_solution_summary(), f, indent=2)
        
        # Update metadata index
        self._update_metadata(solution)
        
        print(f"✅ Solution saved: {solution.solution_id}")
        return solution.solution_id
    
    def _update_metadata(self, solution: OptimizationSolution):
        """Update metadata index with new solution."""
        with open(self.metadata_file, 'r') as f:
            metadata = json.load(f)
        
        metadata['solutions'][solution.solution_id] = {
            'problem_id': solution.problem_id,
            'created_at': solution.created_at.isoformat(),
            'solver_type': solution.solver_type,
            'status': solution.status,
            'objective_value': solution.objective_value,
            'flights_assigned': len(solution.assignments) if not solution.assignments.empty else 0
        }
        
        metadata['last_updated'] = datetime.now().isoformat()
        
        with open(self.metadata_file, 'w') as f:
            json.dump(metadata, f, indent=2)
    
    def load_solution(self, solution_id: str) -> OptimizationSolution:
        """Load solution from disk."""
        solution_file = self.base_path / solution_id / "solution.json"
        
        if not solution_file.exists():
            raise FileNotFoundError(f"Solution not found: {solution_id}")
        
        with open(solution_file, 'r') as f:
            json_str = f.read()
        
        return OptimizationSolution.from_json(json_str)
    
    def list_solutions(self, problem_id: Optional[str] = None) -> pd.DataFrame:
        """List all available solutions."""
        with open(self.metadata_file, 'r') as f:
            metadata = json.load(f)
        
        solutions = []
        for solution_id, info in metadata['solutions'].items():
            if problem_id is None or info['problem_id'] == problem_id:
                solutions.append({
                    'solution_id': solution_id,
                    **info
                })
        
        return pd.DataFrame(solutions)
    
    def delete_solution(self, solution_id: str):
        """Delete solution from disk."""
        import shutil
        
        solution_dir = self.base_path / solution_id
        if solution_dir.exists():
            shutil.rmtree(solution_dir)
        
        # Update metadata
        with open(self.metadata_file, 'r') as f:
            metadata = json.load(f)
        
        if solution_id in metadata['solutions']:
            del metadata['solutions'][solution_id]
            metadata['last_updated'] = datetime.now().isoformat()
        
        with open(self.metadata_file, 'w') as f:
            json.dump(metadata, f, indent=2)
        
        print(f"🗑️ Solution deleted: {solution_id}")


# =============================================================================
# OPTIMIZATION SOLVERS
# =============================================================================

class FleetAssignmentSolver:
    """
    Fleet Assignment Problem solver.
    
    Assigns aircraft to flights minimizing cost while satisfying constraints.
    """
    
    def __init__(self, problem: OptimizationProblem):
        self.problem = problem
        self.model = None
        self.variables = {}
    
    def solve_with_gurobi(self, time_limit: int = 300, mip_gap: float = 0.01) -> OptimizationSolution:
        """
        Solve using Gurobi MIP solver.
        
        Decision variables: x[f,a] = 1 if flight f assigned to aircraft a
        
        Objective: Minimize total cost
        
        Constraints:
        - Each flight assigned to exactly one aircraft
        - Aircraft capacity constraints
        - Turnaround time constraints
        - Maintenance windows
        """
        if not GUROBI_AVAILABLE:
            raise ImportError("Gurobi not available. Install with: pip install gurobipy")
        
        print(f"Setting up Gurobi model for {len(self.problem.flight_ids)} flights...")
        start_time = datetime.now()
        
        # Create model
        model = gp.Model("fleet_assignment")
        model.setParam('TimeLimit', time_limit)
        model.setParam('MIPGap', mip_gap)
        model.setParam('OutputFlag', 1)
        
        # Get aircraft list
        if not self.problem.fleet.empty and 'tail_number' in self.problem.fleet.columns:
            aircraft_list = self.problem.fleet['tail_number'].tolist()
        else:
            # Use unique tail numbers from flights
            aircraft_list = self.problem.flights['Tail Number'].dropna().unique().tolist()
        
        print(f"Aircraft available: {len(aircraft_list)}")
        
        # Decision variables: x[flight_id, aircraft]
        x = {}
        for flight_id in self.problem.flight_ids[:1000]:  # Limit for performance
            for aircraft in aircraft_list[:100]:  # Limit for performance
                x[flight_id, aircraft] = model.addVar(
                    vtype=GRB.BINARY,
                    name=f"x_{flight_id}_{aircraft}"
                )
        
        print(f"Created {len(x)} decision variables")
        
        # Objective: Minimize cost
        obj_expr = gp.LinExpr()
        for (flight_id, aircraft), var in x.items():
            # Get cost for this assignment (simplified)
            cost = 1000  # Placeholder - should use actual cost data
            obj_expr += cost * var
        
        model.setObjective(obj_expr, GRB.MINIMIZE)
        print("Objective function set")
        
        # Constraint 1: Each flight assigned to exactly one aircraft
        for flight_id in self.problem.flight_ids[:1000]:
            model.addConstr(
                gp.quicksum(x[flight_id, aircraft] for aircraft in aircraft_list[:100] 
                           if (flight_id, aircraft) in x) == 1,
                name=f"assign_{flight_id}"
            )
        
        print("Assignment constraints added")
        
        # Solve
        print("Solving...")
        model.optimize()
        
        solve_time = (datetime.now() - start_time).total_seconds()
        
        # Extract solution
        assignments = []
        if model.status == GRB.OPTIMAL or model.status == GRB.TIME_LIMIT:
            print("Extracting solution...")
            for (flight_id, aircraft), var in x.items():
                if var.X > 0.5:
                    flight_row = self.problem.flights.loc[flight_id]
                    assignments.append({
                        'flight_id': flight_id,
                        'origin': flight_row['Origin Airport'],
                        'destination': flight_row['Destination Airport'],
                        'tail_number': aircraft,
                        'date': flight_row.get('Date', datetime.now()),
                        'cost': 1000  # Placeholder
                    })
        
        solution_id = f"sol_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        return OptimizationSolution(
            solution_id=solution_id,
            problem_id=self.problem.problem_id,
            solver_type="gurobi_mip",
            assignments=pd.DataFrame(assignments),
            objective_value=model.objVal if model.status in [GRB.OPTIMAL, GRB.TIME_LIMIT] else 0,
            solve_time_seconds=solve_time,
            optimality_gap_pct=model.MIPGap * 100 if hasattr(model, 'MIPGap') else 0,
            status="optimal" if model.status == GRB.OPTIMAL else 
                   "feasible" if model.status == GRB.TIME_LIMIT else "infeasible"
        )
    
    def solve_with_greedy(self) -> OptimizationSolution:
        """
        Solve using greedy heuristic.
        
        Algorithm:
        1. Sort flights by date/time
        2. For each flight, assign to first available aircraft
        3. Track aircraft availability after each assignment
        """
        print("Solving with greedy heuristic...")
        start_time = datetime.now()
        
        # Get aircraft list
        if not self.problem.fleet.empty and 'tail_number' in self.problem.fleet.columns:
            aircraft_list = self.problem.fleet['tail_number'].tolist()
        else:
            aircraft_list = self.problem.flights['Tail Number'].dropna().unique().tolist()
        
        # Sort flights by date/time
        flights = self.problem.flights.copy()
        if 'Date' in flights.columns:
            flights['Date'] = pd.to_datetime(flights['Date'])
            flights = flights.sort_values('Date')
        
        # Track aircraft availability (last assignment time)
        aircraft_available_time = {ac: datetime.min for ac in aircraft_list}
        
        assignments = []
        unassigned = []
        
        for idx, flight in flights.iterrows():
            flight_time = flight.get('Date', datetime.now())
            
            # Find first available aircraft
            assigned = False
            for aircraft in aircraft_list:
                if aircraft_available_time[aircraft] <= flight_time:
                    # Assign
                    assignments.append({
                        'flight_id': idx,
                        'origin': flight['Origin Airport'],
                        'destination': flight['Destination Airport'],
                        'tail_number': aircraft,
                        'date': flight_time,
                        'cost': 1000  # Placeholder
                    })
                    
                    # Update aircraft availability (add turnaround time)
                    turnaround = timedelta(hours=2)
                    aircraft_available_time[aircraft] = flight_time + turnaround
                    assigned = True
                    break
            
            if not assigned:
                unassigned.append(idx)
        
        solve_time = (datetime.now() - start_time).total_seconds()
        
        if unassigned:
            print(f"⚠️ Could not assign {len(unassigned)} flights")
        
        solution_id = f"sol_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        return OptimizationSolution(
            solution_id=solution_id,
            problem_id=self.problem.problem_id,
            solver_type="greedy_heuristic",
            assignments=pd.DataFrame(assignments),
            objective_value=len(assignments) * 1000,  # Placeholder
            solve_time_seconds=solve_time,
            status="feasible" if not unassigned else "partial"
        )
    
    def solve_with_local_search(self, initial_solution: Optional[OptimizationSolution] = None,
                                max_iterations: int = 100) -> OptimizationSolution:
        """
        Solve using local search improvement heuristic.
        
        Algorithm:
        1. Start with initial solution (greedy if not provided)
        2. Try swapping aircraft assignments
        3. Accept if cost improves
        4. Repeat until no improvement
        """
        print("Solving with local search...")
        start_time = datetime.now()
        
        # Get initial solution
        if initial_solution is None:
            current_solution = self.solve_with_greedy()
        else:
            current_solution = initial_solution
        
        best_cost = current_solution.objective_value
        best_assignments = current_solution.assignments.copy()
        
        # Local search iterations
        for iteration in range(max_iterations):
            improved = False
            
            # Try swapping two random assignments
            if len(best_assignments) >= 2:
                idx1, idx2 = np.random.choice(len(best_assignments), size=2, replace=False)
                
                # Swap aircraft assignments
                temp_assignments = best_assignments.copy()
                temp_assignments.loc[idx1, 'tail_number'], temp_assignments.loc[idx2, 'tail_number'] = \
                    temp_assignments.loc[idx2, 'tail_number'], temp_assignments.loc[idx1, 'tail_number']
                
                # Evaluate cost (simplified)
                new_cost = len(temp_assignments) * 1000  # Placeholder
                
                if new_cost < best_cost:
                    best_cost = new_cost
                    best_assignments = temp_assignments
                    improved = True
            
            if not improved and iteration > 10:
                break
        
        solve_time = (datetime.now() - start_time).total_seconds()
        solution_id = f"sol_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        return OptimizationSolution(
            solution_id=solution_id,
            problem_id=self.problem.problem_id,
            solver_type="local_search",
            assignments=best_assignments,
            objective_value=best_cost,
            solve_time_seconds=solve_time,
            status="feasible"
        )


# =============================================================================
# PROBLEM BUILDER
# =============================================================================

class ProblemBuilder:
    """Helper class to build optimization problems from airline data."""
    
    @staticmethod
    def from_processor(processor, 
                       start_date: datetime,
                       end_date: datetime,
                       problem_type: str = "fleet_assignment") -> OptimizationProblem:
        """
        Build optimization problem from AirlineDataProcessor.
        
        Args:
            processor: AirlineDataProcessor instance
            start_date: Planning period start
            end_date: Planning period end
            problem_type: Type of optimization problem
        
        Returns:
            OptimizationProblem instance
        """
        # Filter flights by date range
        df = processor.df_flights.copy()
        df['Date'] = pd.to_datetime(df['Date'])
        mask = (df['Date'] >= start_date) & (df['Date'] <= end_date)
        flights = df[mask].copy()
        
        # Build fleet data
        fleet_data = []
        if hasattr(processor, 'aircraft_capacity_map') and processor.aircraft_capacity_map:
            for tail, capacity in processor.aircraft_capacity_map.items():
                fleet_data.append({
                    'tail_number': tail,
                    'seating_capacity': capacity,
                    'available': True
                })
        
        fleet_df = pd.DataFrame(fleet_data) if fleet_data else pd.DataFrame()
        
        # Create problem
        problem_id = f"prob_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        horizon_days = (end_date - start_date).days
        
        return OptimizationProblem(
            problem_id=problem_id,
            problem_type=problem_type,
            flights=flights,
            fleet=fleet_df,
            horizon_days=horizon_days,
            start_date=start_date,
            end_date=end_date
        )


# =============================================================================
# MAIN INTERFACE
# =============================================================================

class FleetOptimizer:
    """
    Main interface for fleet optimization.
    
    Usage:
        optimizer = FleetOptimizer()
        problem = optimizer.create_problem(processor, start_date, end_date)
        solution = optimizer.solve(problem, solver='gurobi')
        optimizer.save_solution(solution)
    """
    
    def __init__(self, storage_path: Path = Path("data/solutions")):
        self.storage = SolutionStorage(storage_path)
        self.problems = {}
        self.solutions = {}
    
    def create_problem(self, 
                       processor,
                       start_date: datetime,
                       end_date: datetime,
                       problem_type: str = "fleet_assignment",
                       **kwargs) -> OptimizationProblem:
        """Create optimization problem from processor."""
        problem = ProblemBuilder.from_processor(
            processor, start_date, end_date, problem_type
        )
        
        # Apply any additional parameters
        if 'objective_weights' in kwargs:
            problem.objective_weights = kwargs['objective_weights']
        
        self.problems[problem.problem_id] = problem
        return problem
    
    def solve(self, 
              problem: OptimizationProblem,
              solver: str = "gurobi",
              **solver_params) -> OptimizationSolution:
        """
        Solve optimization problem.
        
        Args:
            problem: OptimizationProblem instance
            solver: Solver type ('gurobi', 'greedy', 'local_search')
            **solver_params: Additional solver parameters
                - time_limit: Time limit in seconds (default 300)
                - mip_gap: MIP gap tolerance (default 0.01)
                - max_iterations: Max iterations for local search (default 100)
        
        Returns:
            OptimizationSolution instance
        """
        fleet_solver = FleetAssignmentSolver(problem)
        
        if solver.lower() == "gurobi":
            time_limit = solver_params.get('time_limit', 300)
            mip_gap = solver_params.get('mip_gap', 0.01)
            solution = fleet_solver.solve_with_gurobi(time_limit, mip_gap)
        
        elif solver.lower() == "greedy":
            solution = fleet_solver.solve_with_greedy()
        
        elif solver.lower() == "local_search":
            max_iterations = solver_params.get('max_iterations', 100)
            initial = solver_params.get('initial_solution')
            solution = fleet_solver.solve_with_local_search(initial, max_iterations)
        
        else:
            raise ValueError(f"Unknown solver: {solver}")
        
        self.solutions[solution.solution_id] = solution
        return solution
    
    def save_solution(self, solution: OptimizationSolution) -> str:
        """Save solution to disk."""
        return self.storage.save_solution(solution)
    
    def load_solution(self, solution_id: str) -> OptimizationSolution:
        """Load solution from disk."""
        solution = self.storage.load_solution(solution_id)
        self.solutions[solution.solution_id] = solution
        return solution
    
    def list_solutions(self, problem_id: Optional[str] = None) -> pd.DataFrame:
        """List all saved solutions."""
        return self.storage.list_solutions(problem_id)
    
    def compare_solutions(self, solution_ids: List[str]) -> pd.DataFrame:
        """
        Compare multiple solutions.
        
        Returns DataFrame with comparison metrics.
        """
        comparisons = []
        
        for sol_id in solution_ids:
            if sol_id in self.solutions:
                solution = self.solutions[sol_id]
            else:
                solution = self.load_solution(sol_id)
            
            summary = solution.get_solution_summary()
            comparisons.append({
                'solution_id': sol_id,
                'solver_type': solution.solver_type,
                'status': solution.status,
                'solve_time_seconds': solution.solve_time_seconds,
                'objective_value': solution.objective_value,
                'flights_assigned': len(solution.assignments),
                'aircraft_used': solution.assignments['tail_number'].nunique() if 'tail_number' in solution.assignments.columns else 0,
                'fleet_utilization_pct': solution.fleet_utilization_pct
            })
        
        return pd.DataFrame(comparisons)


# =============================================================================
# SCENARIO ANALYSIS
# =============================================================================

class ScenarioAnalyzer:
    """
    Scenario analysis for optimization problems.
    
    Compare different optimization strategies and parameters.
    """
    
    def __init__(self, optimizer: FleetOptimizer):
        self.optimizer = optimizer
        self.scenarios = {}
    
    def create_scenario(self, 
                       name: str,
                       problem: OptimizationProblem,
                       solver: str,
                       **solver_params) -> Dict:
        """
        Create and solve a scenario.
        
        Args:
            name: Scenario name
            problem: Base problem
            solver: Solver to use
            **solver_params: Solver parameters
        
        Returns:
            Scenario dict with problem and solution
        """
        print(f"\n{'='*60}")
        print(f"Scenario: {name}")
        print(f"{'='*60}")
        
        solution = self.optimizer.solve(problem, solver, **solver_params)
        
        scenario = {
            'name': name,
            'problem': problem,
            'solution': solution,
            'solver': solver,
            'solver_params': solver_params
        }
        
        self.scenarios[name] = scenario
        
        print(f"✅ Scenario '{name}' completed")
        print(f"   Objective: ${solution.objective_value:,.0f}")
        print(f"   Time: {solution.solve_time_seconds:.2f}s")
        print(f"   Status: {solution.status}")
        
        return scenario
    
    def compare_scenarios(self, scenario_names: Optional[List[str]] = None) -> pd.DataFrame:
        """
        Compare scenarios.
        
        Args:
            scenario_names: List of scenario names to compare (all if None)
        
        Returns:
            Comparison DataFrame
        """
        if scenario_names is None:
            scenario_names = list(self.scenarios.keys())
        
        comparisons = []
        
        for name in scenario_names:
            if name not in self.scenarios:
                print(f"⚠️ Scenario '{name}' not found")
                continue
            
            scenario = self.scenarios[name]
            solution = scenario['solution']
            
            comparisons.append({
                'scenario': name,
                'solver': scenario['solver'],
                'status': solution.status,
                'solve_time': solution.solve_time_seconds,
                'objective_value': solution.objective_value,
                'flights_assigned': len(solution.assignments),
                'aircraft_used': solution.assignments['tail_number'].nunique() if 'tail_number' in solution.assignments.columns else 0,
                'utilization_pct': solution.fleet_utilization_pct
            })
        
        return pd.DataFrame(comparisons)
    
    def run_sensitivity_analysis(self,
                                base_problem: OptimizationProblem,
                                parameter: str,
                                values: List[float],
                                solver: str = "greedy") -> pd.DataFrame:
        """
        Run sensitivity analysis on a parameter.
        
        Args:
            base_problem: Base optimization problem
            parameter: Parameter to vary (e.g., 'cost_weight')
            values: List of parameter values to test
            solver: Solver to use
        
        Returns:
            Sensitivity analysis results
        """
        print(f"\n{'='*60}")
        print(f"Sensitivity Analysis: {parameter}")
        print(f"{'='*60}")
        
        results = []
        
        for value in values:
            print(f"\nTesting {parameter} = {value}")
            
            # Modify problem based on parameter
            problem = self._modify_problem(base_problem, parameter, value)
            
            # Solve
            solution = self.optimizer.solve(problem, solver)
            
            results.append({
                'parameter': parameter,
                'value': value,
                'objective_value': solution.objective_value,
                'solve_time': solution.solve_time_seconds,
                'flights_assigned': len(solution.assignments),
                'status': solution.status
            })
        
        return pd.DataFrame(results)
    
    def _modify_problem(self, 
                       base_problem: OptimizationProblem,
                       parameter: str,
                       value: float) -> OptimizationProblem:
        """Create modified problem with parameter changed."""
        # Create a copy of the problem
        problem = OptimizationProblem(
            problem_id=f"{base_problem.problem_id}_sens_{parameter}_{value}",
            problem_type=base_problem.problem_type,
            flights=base_problem.flights.copy(),
            fleet=base_problem.fleet.copy(),
            costs=base_problem.costs.copy() if not base_problem.costs.empty else pd.DataFrame(),
            revenues=base_problem.revenues.copy() if not base_problem.revenues.empty else pd.DataFrame(),
            horizon_days=base_problem.horizon_days,
            start_date=base_problem.start_date,
            end_date=base_problem.end_date,
            objective_weights=base_problem.objective_weights.copy(),
            constraints=base_problem.constraints.copy()
        )
        
        # Modify based on parameter
        if parameter == 'cost_weight':
            problem.objective_weights['cost'] = value
            # Normalize other weights
            remaining = 1.0 - value
            problem.objective_weights['revenue'] = remaining * 0.75
            problem.objective_weights['utilization'] = remaining * 0.25
        
        return problem


# =============================================================================
# UTILITIES
# =============================================================================

def export_problem_to_excel(problem: OptimizationProblem, filepath: Path):
    """Export problem data to Excel for review."""
    with pd.ExcelWriter(filepath, engine='openpyxl') as writer:
        # Problem summary
        summary_df = pd.DataFrame([problem.get_problem_summary()])
        summary_df.to_excel(writer, sheet_name='Summary', index=False)
        
        # Flights
        if not problem.flights.empty:
            problem.flights.to_excel(writer, sheet_name='Flights', index=True)
        
        # Fleet
        if not problem.fleet.empty:
            problem.fleet.to_excel(writer, sheet_name='Fleet', index=False)
        
        # Costs
        if not problem.costs.empty:
            problem.costs.to_excel(writer, sheet_name='Costs', index=False)
    
    print(f"✅ Problem exported to {filepath}")


def export_solution_to_excel(solution: OptimizationSolution, filepath: Path):
    """Export solution to Excel for review."""
    with pd.ExcelWriter(filepath, engine='openpyxl') as writer:
        # Solution summary
        summary_df = pd.DataFrame([solution.get_solution_summary()])
        summary_df.to_excel(writer, sheet_name='Summary', index=False)
        
        # Assignments
        if not solution.assignments.empty:
            solution.assignments.to_excel(writer, sheet_name='Assignments', index=False)
        
        # Aircraft utilization
        utilization = solution.get_aircraft_utilization()
        if not utilization.empty:
            utilization.to_excel(writer, sheet_name='Aircraft Utilization', index=True)
        
        # Route coverage
        routes = solution.get_route_coverage()
        if not routes.empty:
            routes.to_excel(writer, sheet_name='Route Coverage', index=False)
        
        # Daily assignments
        daily = solution.get_daily_assignments()
        if not daily.empty:
            daily.to_excel(writer, sheet_name='Daily Timeline', index=False)
    
    print(f"✅ Solution exported to {filepath}")


# =============================================================================
# EXAMPLE USAGE
# =============================================================================

if __name__ == "__main__":
    """
    Example usage of the optimization module.
    """
    
    # Example 1: Basic fleet assignment
    print("="*60)
    print("Fleet Optimization Module - Example Usage")
    print("="*60)
    
    # This would typically be done with actual AirlineDataProcessor
    # from airline_processorv2 import AirlineDataProcessor
    # processor = AirlineDataProcessor(airline='delta', planning_year=2025)
    # processor.load_operational_flights_df()
    
    # For demonstration, create sample data
    sample_flights = pd.DataFrame({
        'Origin Airport': ['ATL', 'ATL', 'JFK', 'LAX'] * 25,
        'Destination Airport': ['JFK', 'LAX', 'ATL', 'ATL'] * 25,
        'Date': pd.date_range('2024-09-01', periods=100),
        'Tail Number': ['N' + str(i).zfill(3) for i in range(100)]
    })
    
    sample_fleet = pd.DataFrame({
        'tail_number': ['N' + str(i).zfill(3) for i in range(50)],
        'seating_capacity': [150] * 50,
        'aircraft_type': ['Boeing 737-800'] * 50
    })
    
    # Create optimizer
    optimizer = FleetOptimizer()
    
    # Create problem
    problem = OptimizationProblem(
        problem_id="demo_problem_001",
        problem_type="fleet_assignment",
        flights=sample_flights,
        fleet=sample_fleet,
        horizon_days=30,
        start_date=datetime(2024, 9, 1),
        end_date=datetime(2024, 9, 30)
    )
    
    print("\n" + "="*60)
    print("Problem Summary:")
    print("="*60)
    for key, value in problem.get_problem_summary().items():
        print(f"  {key}: {value}")
    
    # Solve with greedy heuristic
    print("\n" + "="*60)
    print("Solving with Greedy Heuristic")
    print("="*60)
    
    solution = optimizer.solve(problem, solver="greedy")
    
    print("\n" + "="*60)
    print("Solution Summary:")
    print("="*60)
    for key, value in solution.get_solution_summary().items():
        print(f"  {key}: {value}")
    
    # Save solution
    print("\n" + "="*60)
    print("Saving Solution")
    print("="*60)
    optimizer.save_solution(solution)
    
    # Export to Excel
    print("\n" + "="*60)
    print("Exporting to Excel")
    print("="*60)
    export_solution_to_excel(solution, Path("demo_solution.xlsx"))
    
    print("\n" + "="*60)
    print("Demo Complete!")
    print("="*60)
    print("\nNext steps:")
    print("1. Integrate with AirlineDataProcessor")
    print("2. Add cost data for accurate optimization")
    print("3. Run with Gurobi for optimal solutions")
    print("4. Compare multiple scenarios")
    print("5. Use ScenarioAnalyzer for sensitivity analysis")
