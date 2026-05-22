# PhishGuard: Email Authentication Detector

PhishGuard is a complete machine learning-powered solution for detecting phishing emails. It combines a robust Python-based ML pipeline with a professional web interface that supports analyzing email content from screenshots (OCR) and PDF files.

## Project Structure

```
phishing-detector/
├── model/                  # Trained model artifacts
│   ├── phishing_model.pkl
│   ├── vectorizer.pkl
│   └── feature_columns.pkl
├── src/                    # Source code for ML
│   ├── train.py            # Model training script
│   └── predict.py          # Prediction logic & feature extraction
├── templates/              # Web frontend
│   └── index.html          # Professional SPA frontend
├── app.py                  # Flask backend
├── requirements.txt        # Project dependencies
└── README.md               # Project documentation
```

## Features

- **ML Pipeline**: Uses a Random Forest Classifier trained on 2500+ synthetic email samples.
- **Advanced Feature Engineering**:
  - TF-IDF Vectorization for text analysis.
  - URL analysis (count, IP-based, suspicious TLDs like .xyz, .tk, shorteners).
  - Keyword analysis (urgency, security triggers).
  - Simulated sender domain and display name mismatch detection.
- **OCR Integration**: Extract text from email screenshots using Tesseract OCR.
- **PDF Support**: Extract text from PDF email exports using `pdfplumber`.
- **Professional UI**: Clean, dark-themed dashboard with real-time analysis, confidence bars, and risk factor badges.

## Installation

### 1. Clone the repository and navigate to the project
```bash
cd phishing-detector
```

### 2. Install Python dependencies
```bash
pip install -r requirements.txt
```

### 3. Install Tesseract OCR (Required for image analysis)
- **Windows**: Download and install from [UB-Mannheim](https://github.com/UB-Mannheim/tesseract/wiki). Add the installation path to your System Environment Variables.
- **Linux (Ubuntu/Debian)**: `sudo apt update && sudo apt install tesseract-ocr`
- **macOS**: `brew install tesseract`

## Usage

### 1. Train the Model
Run the training script to generate the synthetic dataset and train the classifier.
```bash
python src/train.py
```
This will generate evaluation charts and save the model artifacts in the `model/` directory.

### 2. Run the Web Application
Start the Flask server:
```bash
python app.py
```
Open your browser and navigate to `http://localhost:5000`.

## How it works

1. **Upload**: User uploads an image or PDF of an email.
2. **Extraction**: The backend uses OCR (Tesseract) or PDF parsing to extract the raw text.
3. **Analysis**: The text is passed through the `predict.py` pipeline which extracts over 1000 features (TF-IDF + Custom).
4. **Verdict**: The model returns a probability score and specific reasons for its classification.
