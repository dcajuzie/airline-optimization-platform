# Contributing to Airline OR Platform

## Getting Started

1. **Fork the repository**
2. **Clone your fork**:
   ```bash
   git clone https://github.com/yourusername/airline-optimization-platform.git
   ```
3. **Create a branch**:
   ```bash
   git checkout -b feature/your-feature-name
   ```

## Development Setup

```bash
# Install dependencies
pip install -r requirements.txt
pip install -r requirements-dev.txt

# Run tests
pytest tests/ -v

# Check code style
flake8 src/
black src/ --check
```

## Code Standards

- **Style**: Follow PEP 8, use Black formatter
- **Tests**: Add tests for new features (minimum 70% coverage)
- **Documentation**: Update docstrings and README
- **Type Hints**: Use type hints for function signatures

## Pull Request Process

1. Update documentation
2. Add/update tests
3. Ensure all tests pass
4. Update CHANGELOG.md
5. Submit PR with clear description

## Questions?

Open an issue or contact me at daniel.ajuzie@gmail.com
