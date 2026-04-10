# Sentiment Analysis AI Fullstack

This is a comprehensive, production-ready Sentiment Analysis Web Application converted from an open-source machine learning notebook.

It features a high-accuracy machine learning model operating entirely locally to detect the latent sentiment across texts. The repository is structure with a lightweight analytical python script to establish serialized models, a robust REST backend using **FastAPI**, and a visually stunning gradient-glassmorphic frontend using standard HTML/CSS.

## Project Structure

```
├── train_model.py           # Standalone Python script for text preprocessing and SGD Classifier model training
├── models/                  # Directory containing serialized .joblib files (automatically generated)
├── backend/
│   ├── main.py              # The FastAPI server providing the /predict API endpoint
│   └── requirements.txt     # Python backend dependencies
├── frontend/
│   ├── index.html           # Structure of the web interface
│   ├── style.css            # Custom CSS highlighting dark mode, glassmorphism, and animations
│   └── app.js               # Interaction logic communicating with the /predict endpoint
├── Sentiment_Analysis.ipynb # The original exploratory Jupyter Notebook (Data Exploration)
└── train.txt                # Raw training dataset
```

## Setup & Installation

### Requirements
- Python 3.8+

### 1. Install Dependencies
Navigate to the repository folder and install the required modules:
```powershell
pip install pandas scikit-learn nltk fastapi uvicorn pydantic joblib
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
