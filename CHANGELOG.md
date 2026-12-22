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
- Forecasts are rejected when real PM2.5 covers less than 75% of the input week, instead of running on zeros.
- `POST /forecast` no longer returns 500 for an empty list or mixed timezone offsets, and rejects infinite values.
- The API returns 503 and the dashboard shows a message when the data has not been prepared.
- Report files are read and written as UTF-8 (they were garbled on Windows).
- `requirements.txt` asks for Streamlit 1.51 or newer; the dashboard fails on older versions.
- Model checkpoints are loaded with `torch.load(..., weights_only=True)`, so a tampered `.pt` file cannot run code when loaded.
- Lint warnings reported by ruff (unused import, unsorted imports, unused variables).

## [1.0.0] - 2026-10-13

### Added
- Multi-city PM2.5 forecasting (72 hours ahead from 7 days of input) for 7 Indian cities.
- LSTM, GRU and PatchTST models compared against classical baselines.
- FastAPI service, Streamlit dashboard and Docker image.
