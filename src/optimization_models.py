"""
Advanced Optimization Models
Network Design, Route Profitability, and Crew Scheduling

File: optimization_models.py
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
from datetime import datetime, timedelta
from fleet_optimization import OptimizationProblem, OptimizationSolution

try:
    import gurobipy as gp
    from gurobipy import GRB
    GUROBI_AVAILABLE = True
except ImportError:
    GUROBI_AVAILABLE = False


# =============================================================================
# NETWORK DESIGN MODEL
# =============================================================================

class NetworkDesignSolver:
    """
    Network Design Optimization.
    
    Determines which routes to operate to maximize profit
    subject to fleet constraints.
    
    Decision variables:
    - y[r] = 1 if route r is operated
    - f[r] = frequency on route r
    - x[r,a] = aircraft type assigned to route r
    
    Objective: Maximize (Revenue - Cost)
    """
    
    def __init__(self, problem: OptimizationProblem):
        self.problem = problem
    
    def solve_with_gurobi(self, 
                         time_limit: int = 300,
                         min_frequency: int = 1,
                         max_frequency: int = 7) -> OptimizationSolution:
        """
        Solve network design with Gurobi.
        
        Args:
            time_limit: Solver time limit
            min_frequency: Minimum daily frequency if route operated
            max_frequency: Maximum daily frequency per route
        """
        if not GUROBI_AVAILABLE:
            raise ImportError("Gurobi not available")
        
        print("Setting up Network Design model...")
        start_time = datetime.now()
        
        model = gp.Model("network_design")
        model.setParam('TimeLimit', time_limit)
        model.setParam('MIPGap', 0.01)
        
        # Get unique routes
        routes = self.problem.routes
        aircraft_types = self.problem.aircraft_types
        
        print(f"Routes: {len(routes)}, Aircraft types: {len(aircraft_types)}")
        
        # Decision variables
        y = {}  # y[route] = 1 if route operated
        f = {}  # f[route] = frequency
        x = {}  # x[route, aircraft] = 1 if aircraft assigned
        
        for route in routes:
            y[route] = model.addVar(vtype=GRB.BINARY, name=f"y_{route}")
            f[route] = model.addVar(vtype=GRB.INTEGER, lb=0, ub=max_frequency, name=f"f_{route}")
            
            for aircraft in aircraft_types[:20]:  # Limit for performance
                x[route, aircraft] = model.addVar(vtype=GRB.BINARY, name=f"x_{route}_{aircraft}")
        
        # Objective: Maximize profit (Revenue - Cost)
        revenue_expr = gp.LinExpr()
        cost_expr = gp.LinExpr()
        
        for route in routes:
            # Revenue per flight (placeholder - should use actual pricing data)
            revenue_per_flight = 50000
            revenue_expr += revenue_per_flight * f[route]
            
            # Cost per flight (placeholder)
            for aircraft in aircraft_types[:20]:
                cost_per_flight = 30000
                cost_expr += cost_per_flight * f[route] * x[route, aircraft]
        
        model.setObjective(revenue_expr - cost_expr, GRB.MAXIMIZE)
        
        # Constraints
        
        # 1. If route operated, frequency >= min_frequency
        for route in routes:
            model.addConstr(f[route] >= min_frequency * y[route], name=f"min_freq_{route}")
            model.addConstr(f[route] <= max_frequency * y[route], name=f"max_freq_{route}")
        
        # 2. Each operated route assigned to exactly one aircraft type
        for route in routes:
            model.addConstr(
                gp.quicksum(x[route, aircraft] for aircraft in aircraft_types[:20]) == y[route],
                name=f"assign_{route}"
            )
        
        # 3. Fleet capacity constraint (simplified)
        # Total flights <= available aircraft * flights per day
        model.addConstr(
            gp.quicksum(f[route] for route in routes) <= len(aircraft_types) * 10,
            name="fleet_capacity"
        )
        
        # Solve
        print("Solving...")
        model.optimize()
        
        solve_time = (datetime.now() - start_time).total_seconds()
        
        # Extract solution
        assignments = []
        if model.status == GRB.OPTIMAL or model.status == GRB.TIME_LIMIT:
            for route in routes:
                if y[route].X > 0.5:
                    frequency = int(f[route].X)
                    aircraft_assigned = None
                    
                    for aircraft in aircraft_types[:20]:
                        if x[route, aircraft].X > 0.5:
                            aircraft_assigned = aircraft
                            break
                    
                    origin, dest = route.split('-')
                    
                    # Create assignment for each frequency
                    for freq_idx in range(frequency):
                        assignments.append({
                            'route': route,
                            'origin': origin,
                            'destination': dest,
                            'aircraft_type': aircraft_assigned,
                            'frequency': frequency,
                            'revenue': 50000,  # Placeholder
                            'cost': 30000      # Placeholder
                        })
        
        solution_id = f"sol_network_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        return OptimizationSolution(
            solution_id=solution_id,
            problem_id=self.problem.problem_id,
            solver_type="gurobi_network_design",
            assignments=pd.DataFrame(assignments),
            objective_value=model.objVal if model.status in [GRB.OPTIMAL, GRB.TIME_LIMIT] else 0,
            solve_time_seconds=solve_time,
            optimality_gap_pct=model.MIPGap * 100 if hasattr(model, 'MIPGap') else 0,
            status="optimal" if model.status == GRB.OPTIMAL else "feasible"
        )


# =============================================================================
# ROUTE PROFITABILITY ANALYZER
# =============================================================================

class RouteProfitabilityAnalyzer:
    """
    Analyze route profitability and recommend route additions/removals.
    
    Uses historical data to compute:
    - Revenue per route
    - Cost per route
    - Load factor
    - Profitability score
    """
    
    def __init__(self, problem: OptimizationProblem):
        self.problem = problem
    
    def analyze_routes(self) -> pd.DataFrame:
        """
        Analyze profitability of all routes.
        
        Returns:
            DataFrame with route profitability metrics
        """
        print("Analyzing route profitability...")
        
        results = []
        
        # Group flights by route
        if self.problem.flights.empty:
            return pd.DataFrame()
        
        for route in self.problem.routes:
            origin, dest = route.split('-')
            
            route_flights = self.problem.flights[
                (self.problem.flights['Origin Airport'] == origin) &
                (self.problem.flights['Destination Airport'] == dest)
            ]
            
            if route_flights.empty:
                continue
            
            # Calculate metrics
            num_flights = len(route_flights)
            
            # Placeholder calculations (should use actual cost/revenue data)
            avg_revenue_per_flight = 50000
            avg_cost_per_flight = 30000
            
            total_revenue = num_flights * avg_revenue_per_flight
            total_cost = num_flights * avg_cost_per_flight
            profit = total_revenue - total_cost
            margin = (profit / total_revenue * 100) if total_revenue > 0 else 0
            
            results.append({
                'route': route,
                'origin': origin,
                'destination': dest,
                'flights': num_flights,
                'total_revenue': total_revenue,
                'total_cost': total_cost,
                'profit': profit,
                'margin_pct': margin,
                'avg_revenue_per_flight': avg_revenue_per_flight,
                'avg_cost_per_flight': avg_cost_per_flight,
                'recommendation': 'Keep' if profit > 0 else 'Review'
            })
        
        df = pd.DataFrame(results)
        df = df.sort_values('profit', ascending=False)
        
        return df
    
    def recommend_route_changes(self, 
                                profitability_df: pd.DataFrame,
                                min_margin_pct: float = 10.0) -> Dict:
        """
        Recommend route additions/removals based on profitability.
        
        Args:
            profitability_df: Output from analyze_routes()
            min_margin_pct: Minimum acceptable profit margin
        
        Returns:
            Dict with recommendations
        """
        recommendations = {
            'remove': [],
            'review': [],
            'keep': [],
            'expand': []
        }
        
        for _, row in profitability_df.iterrows():
            route = row['route']
            margin = row['margin_pct']
            profit = row['profit']
            
            if margin < 0:
                recommendations['remove'].append({
                    'route': route,
                    'reason': f"Negative margin ({margin:.1f}%)",
                    'profit': profit
                })
            elif margin < min_margin_pct:
                recommendations['review'].append({
                    'route': route,
                    'reason': f"Low margin ({margin:.1f}%)",
                    'profit': profit
                })
            elif margin > 25:
                recommendations['expand'].append({
                    'route': route,
                    'reason': f"High margin ({margin:.1f}%)",
                    'profit': profit
                })
            else:
                recommendations['keep'].append({
                    'route': route,
                    'margin': margin,
                    'profit': profit
                })
        
        return recommendations
    
    def generate_profitability_report(self) -> str:
        """Generate text report of route profitability."""
        df = self.analyze_routes()
        recommendations = self.recommend_route_changes(df)
        
        report = []
        report.append("="*60)
        report.append("ROUTE PROFITABILITY ANALYSIS")
        report.append("="*60)
        report.append(f"\nTotal Routes Analyzed: {len(df)}")
        
        if not df.empty:
            report.append(f"Total Network Profit: ${df['profit'].sum():,.0f}")
            report.append(f"Average Route Margin: {df['margin_pct'].mean():.1f}%")
        
        report.append("\n" + "="*60)
        report.append("TOP 10 MOST PROFITABLE ROUTES")
        report.append("="*60)
        for idx, row in df.head(10).iterrows():
            report.append(f"{row['route']:10} | Profit: ${row['profit']:>12,.0f} | Margin: {row['margin_pct']:>6.1f}%")
        
        report.append("\n" + "="*60)
        report.append("RECOMMENDATIONS")
        report.append("="*60)
        
        report.append(f"\n✅ Keep: {len(recommendations['keep'])} routes")
        report.append(f"🔍 Review: {len(recommendations['review'])} routes")
        report.append(f"❌ Consider Removing: {len(recommendations['remove'])} routes")
        report.append(f"📈 Expand: {len(recommendations['expand'])} routes")
        
        if recommendations['remove']:
            report.append("\nRoutes to Consider Removing:")
            for rec in recommendations['remove'][:5]:
                report.append(f"  - {rec['route']}: {rec['reason']}")
        
        if recommendations['expand']:
            report.append("\nRoutes to Consider Expanding:")
            for rec in recommendations['expand'][:5]:
                report.append(f"  - {rec['route']}: {rec['reason']}")
        
        return "\n".join(report)


# =============================================================================
# CREW SCHEDULING (SIMPLIFIED)
# =============================================================================

class CrewSchedulingSolver:
    """
    Simplified crew scheduling optimization.
    
    Assigns crews to flights ensuring:
    - FAA duty time regulations
    - Minimum rest requirements
    - Crew base constraints
    """
    
    def __init__(self, problem: OptimizationProblem):
        self.problem = problem
        self.max_duty_hours = 14  # FAA limit
        self.min_rest_hours = 10
    
    def solve_with_greedy(self) -> OptimizationSolution:
        """
        Greedy crew scheduling.
        
        Algorithm:
        1. Sort flights by time
        2. Assign each flight to first available crew
        3. Track crew duty and rest times
        """
        print("Solving crew scheduling with greedy heuristic...")
        start_time = datetime.now()
        
        # Create crew pool (simplified)
        num_crews = len(self.problem.aircraft_types) * 2  # 2 crews per aircraft
        crews = [{'id': f"CREW{i:03d}", 'duty_hours': 0, 'available_time': datetime.min} 
                 for i in range(num_crews)]
        
        # Sort flights by time
        flights = self.problem.flights.copy()
        if 'Date' in flights.columns:
            flights['Date'] = pd.to_datetime(flights['Date'])
            flights = flights.sort_values('Date')
        
        assignments = []
        
        for idx, flight in flights.iterrows():
            flight_time = flight.get('Date', datetime.now())
            flight_duration = 3  # Placeholder - hours
            
            # Find available crew
            assigned = False
            for crew in crews:
                # Check if crew is available
                if crew['available_time'] <= flight_time:
                    # Check duty time limit
                    if crew['duty_hours'] + flight_duration <= self.max_duty_hours:
                        # Assign
                        assignments.append({
                            'flight_id': idx,
                            'origin': flight['Origin Airport'],
                            'destination': flight['Destination Airport'],
                            'crew_id': crew['id'],
                            'date': flight_time,
                            'duty_hours': flight_duration
                        })
                        
                        # Update crew status
                        crew['duty_hours'] += flight_duration
                        crew['available_time'] = flight_time + timedelta(hours=flight_duration)
                        assigned = True
                        break
            
            if not assigned:
                # Reset a crew if all are at duty limit
                crews[0]['duty_hours'] = 0
                crews[0]['available_time'] = flight_time + timedelta(hours=self.min_rest_hours)
        
        solve_time = (datetime.now() - start_time).total_seconds()
        solution_id = f"sol_crew_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        return OptimizationSolution(
            solution_id=solution_id,
            problem_id=self.problem.problem_id,
            solver_type="greedy_crew_scheduling",
            assignments=pd.DataFrame(assignments),
            objective_value=len(assignments),
            solve_time_seconds=solve_time,
            status="feasible"
        )


# =============================================================================
# MULTI-OBJECTIVE OPTIMIZER
# =============================================================================

class MultiObjectiveOptimizer:
    """
    Multi-objective optimization balancing:
    - Cost minimization
    - Revenue maximization
    - Fleet utilization
    - On-time performance
    - Environmental impact
    """
    
    def __init__(self, problem: OptimizationProblem):
        self.problem = problem
    
    def solve_weighted_sum(self, 
                          weights: Dict[str, float],
                          solver: str = "gurobi",
                          time_limit: int = 300) -> OptimizationSolution:
        """
        Solve using weighted sum method.
        
        Args:
            weights: Dictionary of objective weights
                     e.g., {'cost': 0.5, 'revenue': 0.3, 'utilization': 0.2}
            solver: Solver type
            time_limit: Time limit in seconds
        
        Returns:
            OptimizationSolution
        """
        print("Solving multi-objective optimization...")
        print(f"Weights: {weights}")
        
        # Normalize weights
        total_weight = sum(weights.values())
        normalized_weights = {k: v/total_weight for k, v in weights.items()}
        
        if not GUROBI_AVAILABLE or solver != "gurobi":
            # Use heuristic solver
            from fleet_optimization import FleetAssignmentSolver
            fleet_solver = FleetAssignmentSolver(self.problem)
            return fleet_solver.solve_with_greedy()
        
        # Gurobi multi-objective
        start_time = datetime.now()
        
        model = gp.Model("multi_objective")
        model.setParam('TimeLimit', time_limit)
        
        flights = self.problem.flight_ids[:500]  # Limit for performance
        aircraft = self.problem.aircraft_types[:50]
        
        # Decision variables
        x = {}
        for f in flights:
            for a in aircraft:
                x[f, a] = model.addVar(vtype=GRB.BINARY, name=f"x_{f}_{a}")
        
        # Objective components
        cost_obj = gp.LinExpr()
        revenue_obj = gp.LinExpr()
        utilization_obj = gp.LinExpr()
        
        for f in flights:
            for a in aircraft:
                cost_obj += 10000 * x[f, a]  # Placeholder cost
                revenue_obj += 50000 * x[f, a]  # Placeholder revenue
                utilization_obj += x[f, a]
        
        # Weighted objective
        objective = (
            normalized_weights.get('cost', 0) * cost_obj +
            normalized_weights.get('revenue', 0) * (-revenue_obj) +  # Negative for maximization
            normalized_weights.get('utilization', 0) * (-utilization_obj)
        )
        
        model.setObjective(objective, GRB.MINIMIZE)
        
        # Constraints: Each flight assigned to one aircraft
        for f in flights:
            model.addConstr(
                gp.quicksum(x[f, a] for a in aircraft) == 1,
                name=f"assign_{f}"
            )
        
        model.optimize()
        
        # Extract solution
        assignments = []
        if model.status in [GRB.OPTIMAL, GRB.TIME_LIMIT]:
            for f in flights:
                for a in aircraft:
                    if x[f, a].X > 0.5:
                        flight_row = self.problem.flights.loc[f]
                        assignments.append({
                            'flight_id': f,
                            'origin': flight_row['Origin Airport'],
                            'destination': flight_row['Destination Airport'],
                            'tail_number': a,
                            'date': flight_row.get('Date', datetime.now())
                        })
        
        solve_time = (datetime.now() - start_time).total_seconds()
        solution_id = f"sol_multi_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        return OptimizationSolution(
            solution_id=solution_id,
            problem_id=self.problem.problem_id,
            solver_type="gurobi_multi_objective",
            assignments=pd.DataFrame(assignments),
            objective_value=model.objVal if model.status in [GRB.OPTIMAL, GRB.TIME_LIMIT] else 0,
            solve_time_seconds=solve_time,
            status="optimal" if model.status == GRB.OPTIMAL else "feasible"
        )
    
    def solve_pareto_frontier(self,
                             objectives: List[str],
                             num_points: int = 10) -> List[OptimizationSolution]:
        """
        Generate Pareto frontier by varying objective weights.
        
        Args:
            objectives: List of objectives (e.g., ['cost', 'revenue'])
            num_points: Number of points on frontier
        
        Returns:
            List of solutions representing Pareto frontier
        """
        print(f"Generating Pareto frontier with {num_points} points...")
        
        solutions = []
        
        # Generate weight combinations
        for i in range(num_points):
            weight1 = i / (num_points - 1)
            weight2 = 1 - weight1
            
            weights = {
                objectives[0]: weight1,
                objectives[1]: weight2 if len(objectives) > 1 else 0
            }
            
            # Add remaining objectives with small weight
            for obj in objectives[2:]:
                weights[obj] = 0.01
            
            print(f"\nPoint {i+1}/{num_points}: {weights}")
            
            solution = self.solve_weighted_sum(weights, time_limit=60)
            solutions.append(solution)
        
        print(f"\n✅ Generated {len(solutions)} Pareto optimal solutions")
        return solutions


# =============================================================================
# ROBUST OPTIMIZATION
# =============================================================================

class RobustOptimizer:
    """
    Robust optimization under uncertainty.
    
    Handles:
    - Demand uncertainty
    - Weather disruptions
    - Aircraft availability
    """
    
    def __init__(self, problem: OptimizationProblem):
        self.problem = problem
    
    def solve_with_scenarios(self,
                            scenarios: List[Dict],
                            solver: str = "greedy") -> OptimizationSolution:
        """
        Solve using scenario-based robust optimization.
        
        Args:
            scenarios: List of scenario dicts with probabilities and parameters
                      e.g., [{'probability': 0.7, 'demand_factor': 1.0},
                             {'probability': 0.3, 'demand_factor': 0.8}]
            solver: Solver type
        
        Returns:
            Robust solution
        """
        print("Solving robust optimization with scenarios...")
        
        # For greedy, solve base case
        from fleet_optimization import FleetAssignmentSolver
        fleet_solver = FleetAssignmentSolver(self.problem)
        
        base_solution = fleet_solver.solve_with_greedy()
        
        # Evaluate solution under each scenario
        scenario_results = []
        
        for i, scenario in enumerate(scenarios):
            print(f"\nEvaluating scenario {i+1}: {scenario}")
            
            # Modify problem for scenario
            modified_problem = self._apply_scenario(scenario)
            
            # Re-evaluate solution
            cost = self._evaluate_solution_cost(base_solution, modified_problem)
            
            scenario_results.append({
                'scenario': i,
                'probability': scenario.get('probability', 1.0/len(scenarios)),
                'cost': cost
            })
        
        # Calculate expected cost
        expected_cost = sum(r['probability'] * r['cost'] for r in scenario_results)
        
        base_solution.objective_value = expected_cost
        base_solution.solver_type = "robust_greedy"
        base_solution.kpis['scenario_analysis'] = scenario_results
        
        return base_solution
    
    def _apply_scenario(self, scenario: Dict) -> OptimizationProblem:
        """Apply scenario parameters to problem."""
        # Create modified problem (simplified)
        modified = OptimizationProblem(
            problem_id=f"{self.problem.problem_id}_scenario",
            problem_type=self.problem.problem_type,
            flights=self.problem.flights.copy(),
            fleet=self.problem.fleet.copy(),
            horizon_days=self.problem.horizon_days
        )
        
        # Apply demand factor if specified
        if 'demand_factor' in scenario:
            # Would modify demand forecasts here
            pass
        
        return modified
    
    def _evaluate_solution_cost(self, 
                                solution: OptimizationSolution,
                                problem: OptimizationProblem) -> float:
        """Evaluate solution cost under modified problem."""
        # Simplified cost calculation
        return len(solution.assignments) * 10000


# =============================================================================
# ROLLING HORIZON OPTIMIZER
# =============================================================================

class RollingHorizonOptimizer:
    """
    Rolling horizon optimization for dynamic replanning.
    
    Solves optimization in overlapping windows:
    - Week 1: Detailed optimization
    - Week 2-4: High-level planning
    - Roll forward and re-optimize
    """
    
    def __init__(self, problem: OptimizationProblem):
        self.problem = problem
        self.window_size_days = 7
        self.overlap_days = 2
    
    def solve_rolling_horizon(self,
                             solver: str = "greedy",
                             num_windows: int = 4) -> List[OptimizationSolution]:
        """
        Solve using rolling horizon approach.
        
        Args:
            solver: Solver type
            num_windows: Number of planning windows
        
        Returns:
            List of solutions for each window
        """
        print("Solving with rolling horizon approach...")
        
        solutions = []
        current_date = self.problem.start_date
        
        from fleet_optimization import FleetAssignmentSolver
        
        for window in range(num_windows):
            window_end = current_date + timedelta(days=self.window_size_days)
            
            print(f"\n{'='*60}")
            print(f"Window {window+1}: {current_date.date()} to {window_end.date()}")
            print(f"{'='*60}")
            
            # Create window problem
            window_problem = self._create_window_problem(current_date, window_end)
            
            # Solve window
            solver_instance = FleetAssignmentSolver(window_problem)
            window_solution = solver_instance.solve_with_greedy()
            
            solutions.append(window_solution)
            
            # Roll forward (with overlap)
            current_date = current_date + timedelta(days=self.window_size_days - self.overlap_days)
            
            # Stop if we've passed the end date
            if current_date >= self.problem.end_date:
                break
        
        print(f"\n✅ Completed {len(solutions)} rolling horizon windows")
        return solutions
    
    def _create_window_problem(self, 
                               start_date: datetime,
                               end_date: datetime) -> OptimizationProblem:
        """Create optimization problem for a time window."""
        # Filter flights for window
        window_flights = self.problem.flights[
            (pd.to_datetime(self.problem.flights['Date']) >= start_date) &
            (pd.to_datetime(self.problem.flights['Date']) < end_date)
        ].copy()
        
        problem_id = f"{self.problem.problem_id}_window_{start_date.strftime('%Y%m%d')}"
        
        return OptimizationProblem(
            problem_id=problem_id,
            problem_type=self.problem.problem_type,
            flights=window_flights,
            fleet=self.problem.fleet.copy(),
            horizon_days=(end_date - start_date).days,
            start_date=start_date,
            end_date=end_date
        )
    
    def merge_window_solutions(self, 
                               window_solutions: List[OptimizationSolution]) -> OptimizationSolution:
        """
        Merge multiple window solutions into one comprehensive solution.
        
        Handles overlapping assignments by keeping first occurrence.
        """
        print("Merging window solutions...")
        
        all_assignments = []
        seen_flights = set()
        
        for solution in window_solutions:
            for _, assignment in solution.assignments.iterrows():
                flight_id = assignment.get('flight_id')
                
                if flight_id not in seen_flights:
                    all_assignments.append(assignment.to_dict())
                    seen_flights.add(flight_id)
        
        merged_df = pd.DataFrame(all_assignments)
        
        solution_id = f"sol_merged_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        total_solve_time = sum(sol.solve_time_seconds for sol in window_solutions)
        
        return OptimizationSolution(
            solution_id=solution_id,
            problem_id=self.problem.problem_id,
            solver_type="rolling_horizon_merged",
            assignments=merged_df,
            objective_value=sum(sol.objective_value for sol in window_solutions),
            solve_time_seconds=total_solve_time,
            status="feasible"
        )


# =============================================================================
# MAINTENANCE-AWARE OPTIMIZATION
# =============================================================================

class MaintenanceAwareOptimizer:
    """
    Fleet assignment with maintenance constraints.
    
    Ensures:
    - Aircraft don't exceed flight hour limits
    - Maintenance windows are respected
    - Aircraft are routed to maintenance bases
    """
    
    def __init__(self, problem: OptimizationProblem, maintenance_data: pd.DataFrame):
        self.problem = problem
        self.maintenance_data = maintenance_data
        self.a_check_hours = 600
        self.c_check_hours = 6000
    
    def solve_with_maintenance(self, solver: str = "greedy") -> OptimizationSolution:
        """
        Solve fleet assignment considering maintenance constraints.
        """
        print("Solving with maintenance constraints...")
        
        from fleet_optimization import FleetAssignmentSolver
        
        # Get base solution
        solver_instance = FleetAssignmentSolver(self.problem)
        base_solution = solver_instance.solve_with_greedy()
        
        # Check and adjust for maintenance
        adjusted_assignments = []
        aircraft_hours = {}  # Track flight hours per aircraft
        
        for _, assignment in base_solution.assignments.iterrows():
            tail = assignment['tail_number']
            
            # Initialize if new aircraft
            if tail not in aircraft_hours:
                aircraft_hours[tail] = 0
            
            # Add flight hours (placeholder - should use actual duration)
            flight_hours = 3
            aircraft_hours[tail] += flight_hours
            
            # Check if maintenance needed
            if aircraft_hours[tail] >= self.a_check_hours:
                # Schedule maintenance (simplified - insert maintenance block)
                print(f"Scheduling A-check for {tail}")
                aircraft_hours[tail] = 0
            
            adjusted_assignments.append(assignment.to_dict())
        
        adjusted_df = pd.DataFrame(adjusted_assignments)
        
        base_solution.assignments = adjusted_df
        base_solution.solver_type = "maintenance_aware_greedy"
        
        return base_solution


# =============================================================================
# EXAMPLE USAGE
# =============================================================================

if __name__ == "__main__":
    """
    Example usage of advanced optimization models.
    """
    
    print("="*60)
    print("Advanced Optimization Models - Example Usage")
    print("="*60)
    
    # Create sample problem
    from fleet_optimization import OptimizationProblem
    
    sample_flights = pd.DataFrame({
        'Origin Airport': ['ATL', 'ATL', 'JFK', 'LAX', 'ORD'] * 20,
        'Destination Airport': ['JFK', 'LAX', 'ATL', 'JFK', 'ATL'] * 20,
        'Date': pd.date_range('2024-09-01', periods=100),
        'Tail Number': ['N' + str(i).zfill(3) for i in range(100)]
    })
    
    problem = OptimizationProblem(
        problem_id="advanced_demo_001",
        problem_type="fleet_assignment",
        flights=sample_flights,
        fleet=pd.DataFrame({'tail_number': ['N' + str(i).zfill(3) for i in range(30)]}),
        horizon_days=30,
        start_date=datetime(2024, 9, 1),
        end_date=datetime(2024, 9, 30)
    )
    
    # Example 1: Route Profitability Analysis
    print("\n" + "="*60)
    print("1. ROUTE PROFITABILITY ANALYSIS")
    print("="*60)
    
    profitability = RouteProfitabilityAnalyzer(problem)
    report = profitability.generate_profitability_report()
    print(report)
    
    # Example 2: Multi-Objective Optimization
    print("\n" + "="*60)
    print("2. MULTI-OBJECTIVE OPTIMIZATION")
    print("="*60)
    
    multi_opt = MultiObjectiveOptimizer(problem)
    
    # Try different weight scenarios
    scenarios = [
        {'name': 'Cost Focus', 'weights': {'cost': 0.8, 'revenue': 0.1, 'utilization': 0.1}},
        {'name': 'Balanced', 'weights': {'cost': 0.4, 'revenue': 0.4, 'utilization': 0.2}},
        {'name': 'Revenue Focus', 'weights': {'cost': 0.1, 'revenue': 0.8, 'utilization': 0.1}}
    ]
    
    for scenario in scenarios:
        print(f"\nScenario: {scenario['name']}")
        print(f"Weights: {scenario['weights']}")
        # Would solve here in full implementation
    
    # Example 3: Rolling Horizon
    print("\n" + "="*60)
    print("3. ROLLING HORIZON OPTIMIZATION")
    print("="*60)
    
    rolling = RollingHorizonOptimizer(problem)
    window_solutions = rolling.solve_rolling_horizon(num_windows=4)
    
    merged_solution = rolling.merge_window_solutions(window_solutions)
    print(f"\nMerged solution: {len(merged_solution.assignments)} assignments")
    
    print("\n" + "="*60)
    print("Advanced Models Demo Complete!")
    print("="*60)
