# Verify the installation

Run these commands from the repository directory with the virtual environment active.

```bash
python -m pip install -e ".[test]"
python scripts/fetch_demo_assets.py
python -m pytest -q
python scripts/verify_release.py
```

The verification script replays recorded predictions and rule traces and checks that advisory mode preserves the original answer by default. The tests also compare the additional ensemble options against saved pilot predictions. GitHub Actions runs these checks on Linux.

The asset downloader checks the release archive against a pinned SHA-256 digest. To verify and extract a copy you already downloaded from [Releases](https://github.com/hemanth-2104/Adaptive-Traffic-Lab/releases), pass its path explicitly.

```bash
python scripts/fetch_demo_assets.py --archive /path/to/demo-assets-v1.zip
```
