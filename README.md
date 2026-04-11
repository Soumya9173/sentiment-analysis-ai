# Sentiment Analysis AI Fullstack

This is a comprehensive, production-ready Sentiment Analysis Web Application converted from an open-source machine learning notebook.

It features a high-accuracy machine learning model operating entirely locally to detect the latent sentiment across texts. The repository is structure with a lightweight analytical python script to establish serialized models, a robust REST backend using **FastAPI**, and a visually stunning gradient-glassmorphic frontend using standard HTML/CSS.

## Project Structure

```
├── train_model.py           # Standalone Python script for text preprocessing and SGD Classifier model training
├── models/                  # Directory containing serialized .joblib files (automatically generated)
├── backend/
│   ├── main.py              # The FastAPI server with Sentry monitoring and Jinja2 templating
│   ├── .env.example         # Example environment variables (copy this to .env)
│   └── requirements.txt     # Python backend dependencies (FastAPI, Sentry, Jinja2)
├── frontend/
│   ├── index.html           # Structure of the web interface (dynamic Sentry injection)
│   ├── style.css            # Custom CSS highlighting dark mode, glassmorphism, and animations
│   └── app.js               # Interaction logic communicating with the /predict endpoint
├── Sentiment_Analysis.ipynb # The original exploratory Jupyter Notebook (Data Exploration)
└── train.txt                # Raw training dataset
```

## Monitoring & Observability

This project is integrated with **Sentry** for full-stack error tracking and performance monitoring, along with structured Python logging.

### Features

| Feature | Description |
|---|---|
| **🧠 User Input Tracking** | Every `/predict` call attaches the raw user text as Sentry context via `push_scope`. When an error occurs, you see the exact input that caused it — invaluable for ML debugging. |
| **📊 Performance Tracing** | `traces_sample_rate=1.0` captures latency for every request. Sentry surfaces slow `/predict` calls and latency spikes automatically. |
| **📝 Structured Logging** | Python `logging` emits `INFO`-level breadcrumbs (`Prediction requested`, `Prediction result: ...`). Sentry captures these as breadcrumbs alongside errors. |
| **🛡️ Model Health Guards** | If models fail to load at startup, `sentry_sdk.capture_message()` fires immediately. At runtime, the `/predict` endpoint returns a `503` and alerts Sentry if models are missing. |

### Setup Environment Variables
To enable Sentry, create a `.env` file in the `backend/` directory based on the example:

1. Copy the example file:
   ```powershell
   cp backend/.env.example backend/.env
   ```
2. Open `backend/.env` and replace the placeholders with your actual Sentry DSNs.

### Verification
- **Error tracking**: Visit `http://127.0.0.1:8000/sentry-debug` to trigger a test error in Sentry.
- **Performance**: Make a few `/predict` requests and check the Sentry Performance tab for transaction traces.
- **Logging**: Watch the terminal for `INFO:main:Prediction requested` and `INFO:main:Prediction result: <label>` log lines.

## Setup & Installation

### Requirements
- Python 3.8+

### 1. Install Dependencies
Navigate to the repository folder and install the required modules:
```powershell
pip install -r backend/requirements.txt
```

### 2. Train the Model
You must map your target dataset into optimized model files before serving them:
```powershell
python train_model.py
```
> **Note**: This will analyze `train.txt` and generate `sgd_model.joblib`, `label_encoder.joblib`, and `tfidf_vectorizer.joblib` inside a new `models/` directory.

### 3. Run the Backend & Frontend Server
The system is built cohesively. Launch the FastAPI server utilizing `uvicorn`. The frontend is automatically mounted and served on the root path `/`!

```powershell
uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

### 4. Experience the App
Open your favorite web browser and navigate to:
`http://127.0.0.1:8000/`

Enter a sentence in the application, click "Analyze Emotion", and let the AI predict whether the text exhibits anger, sadness, fear, surprise, joy, or love!

## API Usage

The backend API is RESTful. You can directly request sentiment tracking predictions!

**POST /predict**

*Request parameters (JSON):*
```json
{
  "text": "This is amazing!"
}
```

*Response format (JSON):*
```json
{
  "sentiment": "joy"
}
```

## Original Inspiration
This production codebase was generated optimally based upon iterations from `Sentiment_Analysis_(NLP_using_ML).ipynb`.
