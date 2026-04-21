# Commands

## Prerequisites

Make sure you have Python 3.9+ installed.

## 1. Install dependencies

```bash
pip install -r requirements.txt
```

## 2. Train the models

This reads `Dataset.csv`, runs the full preprocessing and training pipeline, and saves all artifacts to `model_artifacts.joblib`.

```bash
python train_model.py
```

Expect this to take 2-4 minutes depending on your machine.

## 3. Launch the dashboard

```bash
streamlit run app.py
```

The app will open at `http://localhost:8501`.

## 4. Run the notebook (optional)

Open `WeatherPrediction.ipynb` in Jupyter or VS Code and run all cells:

```bash
jupyter notebook WeatherPrediction.ipynb
```

