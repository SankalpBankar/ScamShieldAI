# 🛡️ ScamShieldAI – AI-Powered Multi-Modal Scam Detection System

**ScamShieldAI** is an AI-powered financial scam prevention assistant that detects and analyzes potential scams across messages, URLs, QR codes, screenshots, and voice inputs, providing explainable risk assessments and safety recommendations.

The project combines Machine Learning, Deep Learning, OCR, and Speech Recognition to help users identify potentially fraudulent digital communications.

## 🚀 Project Overview

With the increasing number of digital financial scams, identifying suspicious messages, phishing websites, fraudulent QR codes, and scam calls has become increasingly important.

ScamShieldAI provides a unified platform where users can submit different types of digital content and analyze them using AI-based detection models.

The application consists of:
- React.js frontend
- FastAPI backend
- Dedicated AI/ML detection modules

> **Note:** ScamShieldAI is an educational and research prototype. Its predictions are not guaranteed to be correct and should not be treated as proof that any content is safe.

## ✨ Key Features

### 1. Message Scam Detection
- Analyzes suspicious SMS, WhatsApp messages, and emails.
- Uses a DistilBERT-based classification model.
- Classifies messages as SPAM or LEGITIMATE.
- Provides model-estimated scam probability.

### 2. Phishing URL Detection
- Analyzes suspicious website URLs.
- Uses an XGBoost classification model.
- Extracts URL-based features to identify potential phishing websites.
- Displays prediction and model-estimated probability.

### 3. QR Code Detection
- Accepts QR code images.
- Uses OpenCV to detect and decode QR codes.
- Extracts information stored in QR codes.
- Analyzes decoded URLs using the URL detection model.

### 4. Screenshot Scam Detection
- Accepts screenshots containing suspicious messages.
- Uses Tesseract OCR to extract text.
- Analyzes extracted content using the message detection model.
- Identifies potentially suspicious communication patterns.

### 5. Voice Scam Detection
- Accepts uploaded voice recordings.
- Uses OpenAI Whisper for speech-to-text transcription.
- Uses a DistilBERT-based classifier to analyze conversational transcripts.
- Displays transcription and model predictions.

**Important:** Voice detection analyzes transcript content. It does not detect cloned voices or audio deepfakes.

## 🧠 Technologies Used

- **Python 3.11** – Backend and AI development
- **React.js** – Frontend development
- **JavaScript (JSX)** – Frontend programming
- **CSS** – User interface styling
- **Lucide React** – Interface icons
- **FastAPI** – Backend API
- **PyTorch** – Deep Learning framework
- **Hugging Face Transformers** – Transformer models
- **DistilBERT** – Message and voice classification
- **XGBoost** – Phishing URL classification
- **OpenCV** – QR code processing
- **Tesseract OCR** – Screenshot text extraction
- **Whisper** – Voice transcription
- **CUDA** – Optional GPU acceleration

## 📂 Project Structure

```text
ScamShieldAI/
│
├── frontend/
│   ├── public/
│   ├── src/
│   │   ├── App.jsx
│   │   ├── App.css
│   │   └── main.jsx
│   ├── index.html
│   └── package.json
│
├── backend/
│   └── main.py
│
├── ai_models/
│   ├── message_detection/
│   │   ├── model_output/
│   │   ├── predict_message.py
│   │   ├── preprocess_messages.py
│   │   └── train_distilbert.py
│   │
│   ├── url_detection/
│   │   ├── model_output/
│   │   ├── feature_extraction.py
│   │   ├── predict_url.py
│   │   ├── train_xgboost.py
│   │   └── evaluate_xgboost.py
│   │
│   ├── qr_detection/
│   ├── screenshot_detection/
│   │
│   └── voice_detection/
│       ├── model_output/
│       ├── preprocess_icfd.py
│       ├── train_voice_model.py
│       ├── classify_voice.py
│       └── transcribe.py
│
├── datasets/
│   ├── messages/
│   ├── urls/
│   └── voice_detection/
│
├── requirements.txt
├── README.md
└── .gitignore
```

*Note: This is a logical overview. Some folders may contain additional files, datasets, and model artifacts.*

## 📊 Datasets Used

### Message Detection
**Dataset:** [UCI SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection)

- Original records: 5,572
- Cleaned records: 5,158
- Legitimate messages: 4,516
- Spam messages: 642

### URL Detection
**Dataset:** [PhiUSIIL Phishing URL Dataset](https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset)

- Initial records: 235,795
- Processed records: 235,370
- Used to train the XGBoost-based phishing URL detection model.

### Voice Detection
**Dataset:** [ICFD-31k – Indian Conversational Fraud Dataset](https://huggingface.co/datasets/rishia2220/icfd-31k)

- Total processed conversations: 21,000
- Scam conversations: 6,481
- Legitimate conversations: 14,519

The dataset contains synthetic conversational transcripts, not actual phone recordings.

## 📈 Model Performance

The following are recorded development evaluation metrics. These are dataset-specific and do not guarantee real-world performance.

### Message Detection – DistilBERT
- Accuracy: **99.35%**
- Spam Precision: **98.92%**
- Spam Recall: **95.83%**
- Spam F1-Score: **97.35%**

### URL Detection – XGBoost
- Accuracy: **99.74%**
- Phishing Precision: **99.95%**
- Phishing Recall: **99.38%**
- Phishing F1-Score: **99.66%**
- ROC AUC: **0.9981**

### Voice Detection – DistilBERT
- Accuracy: **83.64%**
- Scam Precision: **65.27%**
- Scam Recall: **77.47%**
- Scam F1-Score: **70.85%**

> **Performance Disclaimer:** These metrics are specific to the datasets and evaluation procedures used during development. The voice classifier was evaluated using synthetic conversations and requires further validation on real-world data.

## ⚙️ Installation and Setup

### Prerequisites
- Python 3.11
- Node.js and npm
- Git
- Tesseract OCR
- FFmpeg (if required by the audio transcription setup)
- NVIDIA GPU with CUDA support (optional)

### 1. Clone the Repository

```bash
git clone https://github.com/SankalpBankar/ScamShieldAI.git
cd ScamShieldAI
```

### 2. Set Up Python Environment

```bash
py -3.11 -m venv .venv
```

Activate the environment on Windows:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 3. Install Backend Dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Set Up the Frontend

```bash
cd frontend
npm install
npm install lucide-react
```

Create a `.env` file inside the frontend directory:

```env
VITE_API_URL=http://127.0.0.1:8000
```

Return to the project root:

```bash
cd ..
```

## ▶️ Running the Application

ScamShieldAI requires two separate terminals to run the frontend and backend.

### Terminal 1 – Backend

From the project root:

```powershell
.\.venv\Scripts\Activate.ps1
python -m uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000
```

Backend URL: `http://127.0.0.1:8000`

API Documentation: `http://127.0.0.1:8000/docs`

### Terminal 2 – Frontend

```bash
cd frontend
npm run dev
```

Open the application at:

`http://localhost:5173`

## 🔌 Backend API Endpoints

- `GET /` – Basic API information
- `GET /health` – Backend health status
- `GET /model-info` – Information about loaded models
- `POST /predict/message` – Message scam detection
- `POST /predict/url` – URL phishing detection
- `POST /predict/qr` – QR code scanning
- `POST /predict/screenshot` – Screenshot analysis
- `POST /predict/voice` – Voice transcription and analysis

*Endpoint availability and request formats depend on the current backend implementation.*

## ⚠️ Limitations

- The system may produce false-positive and false-negative predictions.
- A LEGITIMATE prediction does not guarantee that content is safe.
- Message datasets may not represent all modern scam patterns.
- URL detection may be affected by dataset bias and evolving phishing techniques.
- Voice classification is trained on synthetic conversational transcripts rather than real phone recordings.
- Hinglish detection may be inconsistent.
- Hindi and Marathi voice detection have not been independently validated.
- The system does not detect cloned voices or audio deepfakes.
- OCR and speech transcription may be inaccurate when images or audio are unclear.
- Model-estimated probabilities should not be interpreted as guaranteed certainty.

## 🔮 Future Enhancements

- Improve multilingual scam detection for English, Hindi, Hinglish, and Marathi.
- Integrate Explainable AI to highlight suspicious content and detection reasons.
- Improve voice scam detection using diverse conversational datasets.
- Add real-time voice call analysis.
- Integrate updated phishing threat intelligence.
- Improve model evaluation using independent and recent datasets.
- Develop a mobile-friendly application.
- Introduce user feedback mechanisms for future model improvements.

## 🔐 Responsible Use and Security

ScamShieldAI is intended for educational, research, and cybersecurity awareness purposes.

- Never share OTPs, UPI PINs, passwords, or banking credentials with unknown callers or websites.
- Do not rely exclusively on AI predictions when making financial decisions.
- Independently verify suspicious communications through official bank or service-provider channels.
- Avoid uploading confidential recordings or personal information unless you understand how the application processes and stores them.

## 👨‍💻 Project Objective

ScamShieldAI demonstrates the integration of Artificial Intelligence, Machine Learning, Deep Learning, OCR, and Speech Recognition to develop a multi-modal financial scam detection platform.

By combining multiple detection approaches into a single interface, the project aims to improve awareness of digital fraud and help users make safer decisions online.

---

**ScamShieldAI – Think Before You Trust. Stay Safe Online.**