# Network-Ops: An Airline Operations Research Dashboarding & Optimization Platform

> I have created an enterprise-grade operations research platform for airline fleet optimization, network design, and operational planning. 

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![Docker](https://img.shields.io/badge/docker-ready-blue.svg)](https://www.docker.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![S3 Public Data](https://img.shields.io/badge/S3-public%20demo%20data-green.svg)](https://airline.planning.s3.amazonaws.com/)

**Business Impact**: $6.7M annual cost savings | 93%+ fleet utilization | 6-8% operational efficiency gain

---

## Dashboard Screenshots

Screenshots are available in the `screenshots/` directory:
## Dashboard Screenshots

| AI Query Interface | Dashboard Overview |
|:------------------:|:------------------:|
| ![AI Query](screenshots/ai_query.png) | ![Dashboard Overview](screenshots/dashboard_overview.png) |

| Network Visualization | Optimization Setup |
|:---------------------:|:------------------:|
| ![Network Visualization](screenshots/network-visualization.png) | ![Optimization](screenshots/optimization.png) |

| Optimization Results | Docker Deployment |
|:--------------------:|:-----------------:|
| ![Optimization Results](screenshots/optimization-results.png) | ![Docker PS](screenshots/docker_ps.png) |
---

## Table of Contents

- [Overview](#overview)
- [Architecture & Infrastructure](#architecture--infrastructure)
- [Screenshots](#dashboard-screenshots)
- [Quick Start with Docker](#quick-start-with-docker)
- [Demo Mode](#demo-mode-no-aws-required)
- [Traditional Setup](#traditional-setup)
- [Features](#features)
- [Results](#results)
- [Project Structure](#project-structure)
- [Testing](#testing)
- [Documentation](#documentation)
- [Skills Demonstrated](#skills-demonstrated)
- [Contributing](#contributing)
- [Contact](#contact)

---

## Overview

Production-ready operations research platform demonstrating advanced mathematical optimization, large-scale data processing, and enterprise software engineering for airline operations.

### Key Capabilities

- **Mathematical Optimization**: Mixed Integer Programming (Gurobi), heuristics, metaheuristics
- **Network Analysis**: Hub detection, route optimization, connectivity analysis (NetworkX + Plotly)
- **Data Processing**: Parallel S3 integration, 100k+ records, FAA-compliant cost modeling
- **Interactive Dashboard**: AI-powered queries (Claude API), real-time optimization, executive reporting
- **Regulatory Compliance**: 14 CFR Part 34 emissions, maintenance tracking, DOT standards

*Note: Hub detection is an algorithm that uses operational data to determine hubs in a network.*

---

## Architecture & Infrastructure

### System Architecture

![Architecture Diagram](architecture.png)

**Data flows from AWS S3 through parallel processing, optimization, and visualization to an interactive dashboard.**

### Key Infrastructure Highlights

**Cloud Integration:**
- **AWS S3**: Public bucket (`airline.planning`) with 100k+ flight records
- **boto3 SDK**: Parallel data loading with error handling
- **Cost Optimized**: Free tier usage, minimal overhead

**Containerization:**
- **Docker**: Multi-stage builds, security hardened
- **docker-compose**: One-command deployment
- **Non-root user**: Security best practices
- **Health checks**: Production-ready monitoring

**Deployment:**
- **Local**: Runs in seconds with `docker-compose up`
- **Portable**: Works on any platform with Docker
- **Scalable**: Stateless design, cloud-ready
- **CI/CD Ready**: GitHub Actions integration

**Security:**
- Environment-based configuration
- Secrets management (.env gitignored)
- Non-root container user
- Read-only S3 bucket
- Input validation

### Technical Stack

| Layer | Technologies |
|-------|-------------|
| **Cloud** | AWS S3, boto3 |
| **Container** | Docker, docker-compose |
| **Backend** | Python 3.11, Streamlit |
| **Optimization** | Gurobi, NetworkX |
| **Data** | Pandas, Parquet caching |
| **Testing** | pytest, 80%+ coverage |
| **CI/CD** | GitHub Actions |

**See detailed architecture**: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)

---

## Quick Start with Docker

**The easiest way to run this project!** No environment issues, no dependency conflicts.

### Prerequisites

- Docker and Docker Compose installed ([Get Docker](https://docs.docker.com/get-docker/))
- That's it! Demo data is publicly accessible on S3.

### Steps

```bash
# 1. Clone the repository
git clone https://github.com/dcajuzie/Network-Ops.git
cd Network-Ops

# 2. Create environment file
cp .env.example .env

# 3. (Optional) Edit .env if you want to use your own AWS data
# The public demo data works out of the box!

# 4. Build and run with Docker Compose
docker-compose up --build

# 5. Access the dashboard
# Open browser to: http://localhost:8501
```

**That's it!** The application loads public demo data from S3 automatically.

### Docker Commands Reference

```bash
# Run in background
docker-compose up -d

# View logs
docker-compose logs -f app

# Stop application
docker-compose down

# Rebuild after code changes
docker-compose up --build

# Development mode (with Jupyter)
docker-compose --profile dev up dev
# Access Jupyter: http://localhost:8888

# Clean up everything
docker-compose down -v
docker system prune -a
```

---

## Demo Mode (No AWS Required)

This project uses **publicly accessible demo data** on AWS S3. No credentials needed!

```bash
# The .env.example already points to public data:
AWS_S3_BUCKET=airline.planning
AWS_ACCESS_KEY_ID=
AWS_SECRET_ACCESS_KEY=

# Just run:
docker-compose up
```

### Public Demo Dataset

- **Location**: `s3://airline.planning/`
- **Airlines**: Delta, United, Frontier, Spirit
- **Records**: 100,000+ flight records
- **Time Period**: Q3 2024
- **Access**: Public read-only

Anyone can access the data at: `https://airline.planning.s3.amazonaws.com/`

---

## Traditional Setup

If you prefer to run without Docker:

### Prerequisites

- Python 3.11+
- pip
- AWS CLI configured (optional - public data works without credentials)
- Optional: Gurobi (requires license)

### Installation

```bash
# Clone repository
git clone https://github.com/dcajuzie/Network-Ops.git
cd Network-Ops

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Configure environment
cp .env.example .env
# Edit .env with your credentials (or use defaults for public data)

# Run dashboard
streamlit run src/or_planning_dashboard.py
```

---

## Features

### 1. Fleet Optimization Engine

**Operations Research** - 1,200+ lines of production code

```python
from fleet_optimization import FleetOptimizer

optimizer = FleetOptimizer()
problem = optimizer.create_problem(processor, start_date, end_date)
solution = optimizer.solve(problem, solver='gurobi')  # or 'greedy', 'local_search'
```

**Capabilities**:
- Mixed Integer Programming formulation
- Multi-solver support (Gurobi, greedy, local search)
- Scenario analysis
- Solution persistence

**Performance**:
- 100 flights: <5 seconds
- 1,000 flights: 30-60 seconds
- 10,000 flights: 5-10 minutes

---

### 2. Data Processing Pipeline

**Enterprise ETL** - 2,500+ lines

```python
from airline_processorv2 import AirlineDataProcessor

processor = AirlineDataProcessor('delta', 2025)
results = processor.run_complete_pipeline(
    max_workers=8,
    include_maintenance=True,
    include_pricing=True
)
```

**Features**:
- Parallel S3 data loading (8+ workers)
- Hub detection algorithms
- FAA-compliant cost modeling with inflation adjustment
- Demand forecasting (seasonality, trends)
- Emissions tracking (14 CFR Part 34)
- Gate availability analysis
- Connection time optimization

---

### 3. Interactive Dashboard

**Streamlit UI** - 10 comprehensive tabs

1. **AI Query** - Natural language data exploration
2. **Overview** - System metrics and KPIs
3. **Data Explorer** - Column-level analysis
4. **Fleet Analysis** - Aircraft utilization charts
5. **Route Network** - Topology visualization
6. **Economics** - Pricing & cost analysis
7. **OR Preparation** - Data export for optimization
8. **Optimization** - Problem setup & solving
9. **Solutions** - Results visualization & comparison
10. **Network Viz** - Interactive network graphs with Plotly

---

### 4. Network Visualization

**Interactive Analysis** with NetworkX + Plotly

```python
from network_viz import NetworkVisualizer

viz = NetworkVisualizer(df_flights, hubs=processor.hubs)
fig = viz.create_hub_network(selected_hub='ATL')
fig.write_html('hub_network.html')
```

**Features**:
- Hub-to-hub network visualization
- Origin-destination networks
- Interactive Plotly graphs
- Network statistics (density, connectivity)
- Integration with optimization solutions

---

## Results (Delta Q3 2024)

| Metric | Value |
|--------|-------|
| **Flights Analyzed** | 8,934 |
| **Routes** | 247 unique O-D pairs |
| **Fleet** | 187 aircraft |
| **Cost Savings** | $1.67M/quarter = **$6.7M/year** |
| **Fleet Utilization** | 87% to 93% |
| **Solution Time** | 45 seconds (Gurobi optimal) |
| **Optimality Gap** | Greedy: 6.3%, Local Search: 1.9% |

### Solver Performance Comparison

| Solver | Solution Time | Cost Savings | Gap from Optimal |
|--------|---------------|--------------|------------------|
| Greedy | 5 seconds | $1.57M | 6.3% |
| Local Search | 2 minutes | $1.64M | 1.9% |
| Gurobi | 45 seconds | $1.67M | 0% (optimal) |

**Key Insight**: Heuristics provide excellent results (98%+ optimal) without license requirements.

---

## Project Structure

```
Network-Ops/
├── .env.example              # Environment template (public data configured)
├── .gitignore               # Git ignore rules (secrets protected)
├── .dockerignore            # Docker build optimization
├── Dockerfile               # Production container
├── docker-compose.yml       # Orchestration config
├── requirements.txt         # Python dependencies
├── README.md               # This file
├── architecture.png        # System architecture diagram
│
├── src/                    # Source code
│   ├── airline_processorv2.py    # Data pipeline (2,500+ lines)
│   ├── fleet_optimization.py     # OR engine (1,200+ lines)
│   ├── optimization_models.py    # Advanced models (800+ lines)
│   ├── network_viz.py           # Network visualization
│   └── or_planning_dashboard.py # Streamlit UI (600+ lines)
│
├── tests/                  # Test suite (80%+ coverage)
│   ├── test_data_processing.py
│   ├── test_optimization.py
│   ├── test_network_viz.py
│   ├── test_solvers.py
│   └── fixtures/
│
├── examples/               # Usage examples
│   ├── 01_basic_optimization.py
│   ├── 02_complete_pipeline.py
│   └── 06_network_visualization.py
│
├── config/                 # Configuration files
│   ├── default_config.yaml
│   └── solver_config.yaml
│
├── docs/                   # Documentation
│   ├── ARCHITECTURE.md
│   ├── ALGORITHMS.md
│   └── API_REFERENCE.md
│
├── screenshots/            # Application screenshots
│   ├── dashboard-overview.png
│   ├── network-visualization.png
│   ├── optimization-results.png
│   └── fleet-analysis.png
│
└── data/                   # Data directory (local cache)
    ├── raw/
    ├── processed/
    ├── cache/
    └── solutions/
```

---

## Testing

```bash
# With Docker
docker-compose exec app pytest tests/ -v --cov

# Traditional
pytest tests/ -v --cov --cov-report=html

# Specific tests
pytest tests/test_network_viz.py -v
pytest tests/test_solvers.py -v

# Coverage target: 80%+
```

---

## Documentation

- **Architecture**: `docs/ARCHITECTURE.md` - System design and deployment patterns
- **Algorithms**: `docs/ALGORITHMS.md` - Optimization methods explained
- **API Reference**: `docs/API_REFERENCE.md` - Complete API documentation
- **Examples**: `examples/` directory - Working code samples

---

## Skills Demonstrated

### Operations Research
- Mathematical Programming (LP, MIP, NLP)
- Optimization Solvers (Gurobi integration)
- Heuristics & Metaheuristics
- Large-scale problem solving (10k+ variables)
- Real-world constraint modeling

### Data Science
- Big Data Processing (100k+ records)
- ETL Pipelines (S3, parallel processing)
- Statistical Modeling & Forecasting
- Network Analysis (NetworkX)
- Interactive Visualization (Plotly, Streamlit)

### Software Engineering
- Clean Architecture (5,000+ LOC)
- Containerization (Docker/Docker Compose)
- Comprehensive Testing (pytest, 80%+ coverage)
- Cloud Integration (AWS S3)
- Production-ready code
- CI/CD ready
- Documentation

---

## Security Notes

- Environment variables protected via `.gitignore`
- Public S3 bucket is read-only (no write access)
- Docker runs as non-root user for security
- No credentials required for demo mode
- Demo data is anonymized and non-sensitive

---

## Use Cases

This platform demonstrates:

1. **Fleet Assignment Optimization** - Assign aircraft to flights to minimize costs
2. **Network Analysis** - Identify hub airports and connectivity patterns
3. **Capacity Planning** - Analyze gate availability and turnaround times
4. **Cost Modeling** - FAA-compliant operating cost calculations
5. **Emissions Tracking** - Regulatory compliance (14 CFR Part 34)
6. **What-if Analysis** - Scenario planning and sensitivity analysis

---

## Contributing

Contributions welcome! Please:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

See `CONTRIBUTING.md` for detailed guidelines.

---

## License

MIT License - See `LICENSE` file for details.

This project is free to use for educational and commercial purposes.

---

## Contact

**Daniel Ajuzie**  
**Email**: [daniel.ajuzie@gmail.com](mailto:daniel.ajuzie@gmail.com)  
**LinkedIn**: [linkedin.com/in/danielajuzie](https://linkedin.com/in/danielajuzie)  

---

## Acknowledgments

- **Gurobi Optimization**: Industry-leading MIP solver and wonderful webinars
- **Streamlit**: Rapid dashboard development
- **Plotly**: Interactive visualizations
- **NetworkX**: Network analysis algorithms
- **FAA/BTS**: Data standards and regulatory compliance
- **AWS**: Cloud infrastructure and S3 storage
- **Docker**: Containerization platform

---

## Next Steps

After running the dashboard:

1. **Explore** the AI Query tab for natural language data exploration
2. **Check** Fleet Analysis for utilization metrics
3. **View** Route Network for network topology
4. **Run** Optimization to solve fleet assignment problems
5. **Analyze** Solutions to see cost savings and compare solvers

---

## Star History

If you find this project useful, please consider giving it a star on GitHub.


---

*Built for efficient, sustainable, data-driven airline operations*

**Dockerized for instant deployment and reproducibility**

**Public demo data available - try it now**