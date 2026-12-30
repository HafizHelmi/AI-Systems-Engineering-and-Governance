# BSD3513 Lab 6: vehicle type checker

An end-to-end MLOps project. A model looks at 18 measurements of a vehicle's outline and says
whether it is a bus, a van or a car. When it is unsure, or the outline is unlike anything it was
trained on, it asks for an operator instead of guessing.

- Public app: ADD YOUR STREAMLIT LINK
- Author: Muhammad Hafiz bin Muhammad Helmi (SD24075), section 01G

```mermaid
flowchart LR
    Data[(data/vehicle.csv)] --> Train[Train and evaluate]
    Train --> Model[(models/*.joblib)]
    Train --> MLflow[MLflow runs]
    Model --> API[FastAPI]
    API -- API_URL set --> App[Streamlit app]
    Model -- no API_URL --> App
    User --> App
    Push[GitHub push] --> CI[Actions: lint, test, build]
    Push --> Cloud[Streamlit Community Cloud]
```

## Set up (Python 3.11 or newer)

Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
```

macOS or Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
```

If PowerShell blocks the activation script, run
`Set-ExecutionPolicy -Scope Process RemoteSigned` first.

## Run

| What | Command | Address |
|---|---|---|
| Web app | `streamlit run Home.py` | http://localhost:8501 |
| Train and record runs | `python -m mlops_lab.train_custom classification data/vehicle.csv --target "Vehicle"` | |
| MLflow | `mlflow ui --backend-store-uri sqlite:///mlflow.db` | http://localhost:5000 |
| API | `uvicorn api.main:app --reload` | http://localhost:8000/docs |
| Both in Docker | `docker compose up --build`, then `docker compose ps` | both of the above |
| Tests | `ruff check .` and `pytest` | |

`data/request_valid.json` and `data/request_invalid.json` are ready to paste into `/docs`.
They should return 200 and 422.

The training command also works with other data and tasks. Useful options are `--model`, `--C`,
`--k`, `--drop` and `--no-scale`. Training replaces the saved model, and the home page only
works with a model trained on `data/vehicle.csv`.

## Layout

| Path | Purpose |
|---|---|
| `Home.py`, `views/` | Web app |
| `api/` | FastAPI service |
| `mlops_lab/` | Shared code: data checks, training, prediction, MLflow, gate rule |
| `scripts/` | Data preparation, and the analysis behind the report |
| `data/`, `models/`, `reports/` | Dataset, saved model, figures and numbers |
| `tests/`, `.github/workflows/ci.yml` | Automated tests and the CI jobs |

## Data

Statlog (Vehicle Silhouettes), P. Mowforth and B. Shepherd, Turing Institute, Glasgow, Scotland.
UCI Machine Learning Repository, https://doi.org/10.24432/C5HG6N. `data/vehicle_raw.csv` is the
846-row version from the R package mlbench. `scripts/prepare_data.py` gives the columns readable
names and removes eight odd rows.

The outlines come from four toy vehicles photographed in a laboratory. This is coursework and
must not be used to charge or stop real drivers.
