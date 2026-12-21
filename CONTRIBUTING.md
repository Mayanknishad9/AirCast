# Contributing to AirCast

Thanks for your interest in improving AirCast. Bug reports, fixes, docs and new models are all welcome.

## Reporting bugs and asking for features

Open an [issue](https://github.com/Mayanknishad9/AirCast/issues). For a bug, include your Python
version, OS, the command you ran and the full error. For security problems, follow
[SECURITY.md](SECURITY.md) instead of opening a public issue.

## Development setup

```bash
git clone https://github.com/Mayanknishad9/AirCast.git
cd AirCast
pip install -r requirements.txt
pip install -e .
```

## Making a change

1. Fork the repository and create a branch from `main`.
2. Keep each pull request to one change.
3. Add or update tests in `tests/` for any change in behavior.
4. Run the test suite and make sure it passes:

   ```bash
   pytest
   ```

5. Run the linter and the security scanner, and fix what they report:

   ```bash
   ruff check .
   bandit -r src api app -ll
   ```

6. Open a pull request that explains what changed and why. CI runs the tests, ruff and bandit on every pull request.

## Coding style

- Follow [PEP 8](https://peps.python.org/pep-0008/) and match the style of the surrounding code.
- Use clear names and keep functions small.
- Do not commit datasets, credentials or large generated files.

## License

By contributing, you agree that your contributions are licensed under the [MIT License](LICENSE).
