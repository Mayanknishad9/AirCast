# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added
- `SECURITY.md` with a private vulnerability reporting process.
- `CONTRIBUTING.md` with setup, testing and pull request guidelines.
- GitHub Actions workflow that runs the test suite on every push and pull request.

## [1.0.0] - 2026-10-13

### Added
- Multi-city PM2.5 forecasting (72 hours ahead from 7 days of input) for 7 Indian cities.
- LSTM, GRU and PatchTST models compared against classical baselines.
- FastAPI service, Streamlit dashboard and Docker image.
