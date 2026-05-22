from flask import Flask, request, jsonify, render_template
import os
import pytesseract
from PIL import Image
import pdfplumber
import io
import sys

# Ensure src directory is in path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), 'src')))
from predict import predict_email

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 10 * 1024 * 1024  # 10MB limit

ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'pdf'}

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def extract_text_from_image(file_bytes):
    try:
        image = Image.open(io.BytesIO(file_bytes))
        # Optional: Preprocessing image for better OCR could be added here
        text = pytesseract.image_to_string(image)
        return text
    except Exception as e:
        print(f"OCR Error: {e}")
        return ""

def extract_text_from_pdf(file_bytes):
    try:
        text = ""
        with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"
        return text
    except Exception as e:
        print(f"PDF Extraction Error: {e}")
        return ""

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/analyze', methods=['POST'])
def analyze():
    if 'file' not in request.files:
        return jsonify({"error": "No file part"}), 400
    
    file = request.files['file']
    
    if file.filename == '':
        return jsonify({"error": "No selected file"}), 400
    
    if file and allowed_file(file.filename):
        try:
            file_bytes = file.read()
            filename = file.filename.lower()
            
            extracted_text = ""
            if filename.endswith(('.png', '.jpg', '.jpeg')):
                extracted_text = extract_text_from_image(file_bytes)
            elif filename.endswith('.pdf'):
                extracted_text = extract_text_from_pdf(file_bytes)
                
            if not extracted_text.strip():
                return jsonify({
                    "label": "Unknown",
                    "confidence": 0,
                    "reasons": ["Could not extract any text from the file. Please ensure the image is clear or the PDF contains selectable text."],
                    "extracted_text_preview": ""
                })
                
            # Run prediction
            result = predict_email(extracted_text)
            return jsonify(result)
            
        except Exception as e:
            return jsonify({"error": f"Server error during analysis: {str(e)}"}), 500
    
    return jsonify({"error": "File type not allowed. Please upload PNG, JPG, or PDF."}), 400

if __name__ == '__main__':
    # Check for model artifacts
    if not os.path.exists('model/phishing_model.pkl'):
        print("\n" + "="*50)
        print("WARNING: Model files not found!")
        print("Please run 'python src/train.py' to train the model first.")
        print("="*50 + "\n")
    
    # Check for Tesseract
    try:
        pytesseract.get_tesseract_version()
    except Exception:
        print("\n" + "!"*50)
        print("WARNING: Tesseract-OCR not found in system path.")
        print("Image OCR will not work until Tesseract is installed.")
        print("!"*50 + "\n")

    app.run(debug=True, host='0.0.0.0', port=5000)
