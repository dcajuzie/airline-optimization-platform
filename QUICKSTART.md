# 🚀 Quick Start Guide (5 Minutes)

Get the Airline Optimization Platform running in under 5 minutes!

---

## For Recruiters & Hiring Managers

This guide gets you from zero to a running dashboard as fast as possible.

---

## ⚡ Super Quick Start (Docker - Recommended)

### 1. Install Docker

If you don't have Docker:
- **Mac/Windows**: [Download Docker Desktop](https://www.docker.com/products/docker-desktop)
- **Linux**: `curl -fsSL https://get.docker.com | sh`

### 2. Clone & Run

```bash
# Clone the repository
git clone https://github.com/yourusername/airline-optimization-platform.git
cd airline-optimization-platform

# Create environment file
cp .env.example .env

# Edit .env and add your AWS credentials (at minimum):
# AWS_ACCESS_KEY_ID=your_key_here
# AWS_SECRET_ACCESS_KEY=your_secret_here
# AWS_S3_BUCKET=your_bucket_name

# Build and run (this may take 2-3 minutes first time)
docker-compose up --build
```

### 3. Access Dashboard

Open your browser to: **http://localhost:8501**

**That's it!** The dashboard is now running.

---

## 🎯 What to Look At

Once the dashboard loads:

1. **Overview Tab** - See high-level metrics
2. **Fleet Analysis** - View aircraft utilization charts
3. **Route Network** - Interactive network visualization
4. **Network Viz** - Advanced network graphs
5. **Optimization Tab** - Try running an optimization (click "Solve Problem")

---

## 🐛 Troubleshooting

### "Port 8501 already in use"

```bash
# Stop the container
docker-compose down

# Or use a different port
# Edit docker-compose.yml: change "8501:8501" to "8502:8501"
# Then access at http://localhost:8502
```

### "AWS credentials error"

Make sure your `.env` file has:
```
AWS_ACCESS_KEY_ID=your_actual_key
AWS_SECRET_ACCESS_KEY=your_actual_secret
AWS_S3_BUCKET=your_bucket_name
```

### "Docker not found"

Install Docker first:
- Mac/Windows: https://www.docker.com/products/docker-desktop
- Linux: `curl -fsSL https://get.docker.com | sh`

### Data Not Loading

**Option 1**: Use demo mode
```bash
# In .env file, set:
DEMO_MODE=true
```

**Option 2**: Check S3 bucket permissions
- Ensure your AWS credentials have read access to the S3 bucket
- Verify bucket name is correct in .env

---

## 💡 Without Docker (Traditional Setup)

If you prefer not to use Docker:

```bash
# 1. Create virtual environment
python3.11 -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Set up environment
cp .env.example .env
# Edit .env with your credentials

# 4. Run dashboard
streamlit run src/or_planning_dashboard.py
```

Access at: http://localhost:8501

---

## 📊 Demo Mode (No AWS Required)

Want to test without AWS credentials?

```bash
# In .env file:
DEMO_MODE=true

# Then run normally:
docker-compose up
```

This uses local sample data instead of S3.

---

## 🎥 Video Walkthrough

[Link to video demonstration if available]

---

## 📧 Questions?

- **GitHub Issues**: [Project Issues Page]
- **Email**: your.email@example.com
- **LinkedIn**: [Your LinkedIn Profile]

---

## ⏱️ Time Breakdown

- Install Docker: 2 minutes
- Clone & configure: 1 minute
- First build: 2-3 minutes
- **Total**: ~5 minutes

Subsequent runs are instant (no rebuild needed).

---

## 🎓 Next Steps

After you're up and running:

1. Read `README.md` for comprehensive documentation
2. Check `docs/ARCHITECTURE.md` for system design
3. Try examples in `examples/` directory
4. Run tests: `docker-compose exec app pytest tests/`

---

*Your feedback is valuable! Let me know if you encounter any issues.*
