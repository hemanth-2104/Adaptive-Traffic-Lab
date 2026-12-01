# Adaptive Traffic Lab

A local demo for answering yes-or-no questions about traffic scenes. Compare model predictions and inspect the facts and rules that flag possible contradictions. The demo uses cached features and runs on CPU without downloading the Qwen model.

## Install and run

Use Python 3.11–3.13. Python 3.12 is recommended.

```bash
git clone https://github.com/hemanth-2104/Adaptive-Traffic-Lab.git
cd Adaptive-Traffic-Lab
python -m venv .venv
```

Activate the environment.

- macOS or Linux: `source .venv/bin/activate`
- Windows PowerShell: `.venv\Scripts\Activate.ps1`

From the repository directory, install the package, download the verified demo assets, and start the server.

```bash
python -m pip install -e .
python scripts/fetch_demo_assets.py
python run_demo.py
```

Open [localhost:8573](http://127.0.0.1:8573). Press Ctrl+C in the terminal to stop the server. To use a different port, run `python run_demo.py --port 8574` and open [localhost:8574](http://127.0.0.1:8574).

### Optional camera images

The demo works with cached predictions alone. To display the original camera views, obtain the nuScenes image archive from the [DriveLM data preparation instructions](https://github.com/OpenDriveLab/DriveLM/blob/main/docs/data_prep_nus.md) under its source terms, then point the image preparation script to the downloaded archive.

```bash
python scripts/prepare_demo_images.py --archive /path/to/drivelm_images.zip
```

## Use the demo

In **Explore scenes**, choose a question and a classifier. The default ensemble uses advisory checking, which shows a proposed correction while preserving the model's answer. The example buttons open cases that illustrate different outcomes.

See the [demo guide](docs/DEMO.md) for the controls, the [evaluation notes](docs/EVALUATION.md) for research and reproduction details, and the [third-party notices](THIRD_PARTY_NOTICES.md) for data and model terms.
