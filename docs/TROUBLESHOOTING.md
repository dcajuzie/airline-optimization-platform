# Troubleshooting Guide

## Common Issues

### 1. Import Errors
**Problem**: `ModuleNotFoundError: No module named 'fleet_optimization'`
**Solution**:
```python
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))
```

### 2. Gurobi License Error
**Problem**: `GurobiError: No Gurobi license found`
**Solution**: 
- Install license: https://www.gurobi.com/downloads/
- Use heuristic solvers instead: `solver='greedy'`

### 3. AWS S3 Access Denied
**Problem**: `botocore.exceptions.ClientError: Access Denied`
**Solution**: Check `.env` file has correct credentials

### 4. Dashboard Not Loading
**Problem**: Streamlit dashboard crashes
**Solution**:
```bash
pip install --upgrade streamlit plotly pandas
streamlit cache clear
```

### 5. Network Viz Error
**Problem**: `Invalid property 'titlefont'`
**Solution**: Update Plotly: `pip install plotly>=5.14.0`
