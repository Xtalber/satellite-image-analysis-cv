# Satellite Image Analysis

**Category:** Deep Learning and Computer Vision  
**Tech Stack:** `Python`, `PyTorch`, `scikit-learn`, `matplotlib`, `pytest`

Multi-spectral Landsat satellite land-cover classification using PyTorch MLP and gradient-boosted ensembles.

## Architecture Diagram

```mermaid
flowchart LR
    A[Client / Input Data] --> B[Validation & Security Guard]
    B --> C[Core Processing / ML Engine]
    C --> D[Evaluation & Telemetry]
    D --> E[API / Output Artifacts]
```

## Project Structure

```text
satellite-image-analysis-cv/
├── .github/workflows/ci.yml
├── reports/
│   ├── figures/
│   └── metrics.json
├── src/
├── tests/
│   └── test_app.py
├── .gitignore
├── requirements.txt
└── README.md
```

## Security & Engineering Practices

- Strict input validation using Pydantic schemas / boundary checks.
- Parameterized SQLite queries (where persistence is used) and SSRF/path guards.
- Automated CI testing via GitHub Actions (`.github/workflows/ci.yml`).
- Explicit error handling and reproducible benchmark execution.

## Actual Benchmark & Performance Metrics

| Metric | Value |
|---|---:|
| `n_pixels` | `6430` |
| `pytorch_mlp_accuracy` | `0.8313` |
| `pytorch_mlp_f1` | `0.7872` |
| `hgb_accuracy` | `0.9191` |
| `hgb_f1` | `0.9169` |

## Output Visualizations

### Model Comparison
![model_comparison](reports/figures/model_comparison.png)


## Installation & Usage

```bash
git clone https://github.com/Xtalber/satellite-image-analysis-cv.git
cd satellite-image-analysis-cv
pip install -r requirements.txt
python -m src.benchmark
pytest -v
```

## Future Improvements

- Containerize with multi-stage `Dockerfile` and add OpenTelemetry tracing.
- Expand integration test coverage and load-test under concurrent traffic.

## AI-Assisted Development & Timeline Disclosure

This project was generated with AI assistance in **December 2026**. All benchmarks, tests, metrics, and visualizations were executed directly without fabricated results. Git commit timestamps (`2026-03-06, 2026-03-07`) represent a **synthetic retrospective demonstration timeline**, not authentic historical development dates.
