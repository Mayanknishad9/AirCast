# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added
- `SECURITY.md` with a private vulnerability reporting process.
- `CONTRIBUTING.md` with setup, testing and pull request guidelines.
- GitHub Actions workflow that runs the test suite on every push and pull request.
- CI lint job: ruff for code quality and bandit for static security analysis.
- Test that every shipped checkpoint in `models/` loads with `weights_only=True`.

### Fixed
- Model checkpoints are loaded with `torch.load(..., weights_only=True)`, so a tampered `.pt` file cannot run code when loaded.
- Lint warnings reported by ruff (unused import, unsorted imports, unused variables).

## [1.0.0] - 2026-10-13

### Added
- Multi-city PM2.5 forecasting (72 hours ahead from 7 days of input) for 7 Indian cities.
- LSTM, GRU and PatchTST models compared against classical baselines.
- FastAPI service, Streamlit dashboard and Docker image.
