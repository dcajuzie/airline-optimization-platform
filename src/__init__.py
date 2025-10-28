"""
Airline Operations Research Platform
Enterprise-grade OR platform for fleet optimization
"""

__version__ = "1.0.0"
__author__ = "Daniel Ajuzie"

from .fleet_optimization import FleetOptimizer, OptimizationProblem
from .airline_processorv2 import AirlineDataProcessor

__all__ = ['FleetOptimizer', 'OptimizationProblem', 'AirlineDataProcessor']
```

## 8. Gitignore

**.gitignore**
```
# Python
__pycache__/
*.py[cod]
*.so
.Python
*.egg-info/
dist/
build/

# Virtual Environments
venv/
env/

# IDEs
.vscode/
.idea/
*.swp

# Data Files
data/raw/*
data/processed/*
data/solutions/*
data/cache/*
*.csv
*.xlsx

# Except test fixtures
!tests/fixtures/*.csv

# Environment
.env
*.log
logs/

# Gurobi
gurobi.lic

# OS
.DS_Store
Thumbs.db
