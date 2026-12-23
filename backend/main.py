
from contextlib import asynccontextmanager
from pathlib import Path
from io import BytesIO
import json
import re
import tempfile

import cv2
import numpy as np
import pandas as pd
import torch
import pytesseract

from PIL import Image, ImageOps

from fastapi import FastAPI, HTTPException, UploadFile, File
from pydantic import BaseModel, Field
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from xgboost import XGBClassifier

from ai_models.url_detection.feature_extraction import extract_features


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MESSAGE_MODEL_DIR = (
    PROJECT_ROOT / "ai_models" / "message_detection" / "model_output"
)

URL_MODEL_DIR = (
    PROJECT_ROOT / "ai_models" / "url_detection" / "model_output"
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MAX_IMAGE_SIZE = 5 * 1024 * 1024
MAX_AUDIO_SIZE = 15 * 1024 * 1024
MAX_SCREENSHOT_URLS = 20

ALLOWED_AUDIO_EXTENSIONS = {
    ".wav", ".mp3", ".m4a", ".ogg", ".webm", ".flac",
    ".mpeg", ".mpga"
}

ALLOWED_AUDIO_TYPES = {
    "audio/wav",
    "audio/x-wav",
    "audio/wave",
    "audio/mpeg",
    "audio/mp3",
    "audio/mp4",
    "audio/x-m4a",
    "audio/ogg",
    "audio/webm",
    "audio/flac",
    "audio/x-flac",
    "application/octet-stream",
}

# Configure Tesseract for Windows
pytesseract.pytesseract.tesseract_cmd = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)


# --------------------------------------------------
# GLOBAL MODEL VARIABLES
# --------------------------------------------------

message_tokenizer = None
message_model = None

url_model = None
url_feature_columns = None

transcribe_audio = None
voice_classifier = None


# --------------------------------------------------
# MODEL LOADING
# --------------------------------------------------

def load_message_model():

    global message_tokenizer, message_model

    print("\nLoading ScamShield message detection model...")

    message_tokenizer = AutoTokenizer.from_pretrained(
        str(MESSAGE_MODEL_DIR)
    )

    message_model = AutoModelForSequenceClassification.from_pretrained(
        str(MESSAGE_MODEL_DIR)
    )

    message_model.to(DEVICE)
    message_model.eval()

    print("Message detection model loaded successfully!")


def load_url_model():

    global url_model, url_feature_columns

    print("\nLoading ScamShield URL detection model...")

    url_model = XGBClassifier()

    url_model.load_model(
        str(URL_MODEL_DIR / "xgboost_url_model.json")
    )

    with open(
        URL_MODEL_DIR / "feature_columns.json",
        "r"
    ) as file:

        url_feature_columns = json.load(file)

    print("URL detection model loaded successfully!")


def load_voice_model():

    global transcribe_audio, voice_classifier

    print("\nLoading ScamShield voice models...")

    from ai_models.voice_detection.transcribe import (
        transcribe_audio as whisper_transcribe
    )

    from ai_models.voice_detection.classify_voice import (
        analyze_voice_transcript
    )

    transcribe_audio = whisper_transcribe
    voice_classifier = analyze_voice_transcript

    print("Whisper transcription model loaded successfully!")
    print("Dedicated voice scam classifier loaded successfully!")


# --------------------------------------------------
# APPLICATION LIFESPAN
# --------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):

    print("\nStarting ScamShield AI backend...")
    print("Selected device:", DEVICE)

    load_message_model()
    load_url_model()
    load_voice_model()

    print("\nAll ScamShield models loaded successfully!")

    yield

    print("\nShutting down ScamShield backend...")


app = FastAPI(
    title="ScamShield API",
    description="AI-powered scam and phishing detection system",
    version="1.4.0",
    lifespan=lifespan,
)


# --------------------------------------------------
# REQUEST MODELS
# --------------------------------------------------

class MessageRequest(BaseModel):

    text: str = Field(
        min_length=1,
        max_length=5000
    )


class URLRequest(BaseModel):

    url: str = Field(
        min_length=1,
        max_length=2048
    )


# --------------------------------------------------
# MESSAGE ANALYSIS
# --------------------------------------------------

def analyze_message(text: str):

    if message_model is None or message_tokenizer is None:

        raise HTTPException(
            status_code=503,
            detail="Message detection model is not loaded."
        )

    text = text.strip()

    if not text:

        raise HTTPException(
            status_code=400,
            detail="Message cannot be empty."
        )

    inputs = message_tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=128,
    )

    inputs = {
        key: value.to(DEVICE)
        for key, value in inputs.items()
    }

    with torch.no_grad():

        outputs = message_model(**inputs)

        probabilities = torch.softmax(
            outputs.logits,
            dim=1
        )[0]

    legitimate_probability = float(
        probabilities[0].item()
    )

    spam_probability = float(
        probabilities[1].item()
    )

    prediction = (
        "SPAM"
        if spam_probability >= 0.5
        else "LEGITIMATE"
    )

    return {
        "prediction": prediction,
        "legitimate_probability": round(
            legitimate_probability, 4
        ),
        "spam_probability": round(
            spam_probability, 4
        ),
        "device": str(DEVICE),
        "warning": (
            "This model detects SMS spam patterns. "
            "It cannot guarantee that a message is safe."
        ),
    }


# --------------------------------------------------
# URL ANALYSIS
# --------------------------------------------------

def analyze_url(url: str):

    if url_model is None or url_feature_columns is None:

        raise HTTPException(
            status_code=503,
            detail="URL detection model is not loaded."
        )

    features = extract_features(url)

    input_data = pd.DataFrame(
        [features]
    )[url_feature_columns]

    probabilities = url_model.predict_proba(
        input_data
    )[0]

    legitimate_probability = float(probabilities[0])
    phishing_probability = float(probabilities[1])

    prediction = (
        "PHISHING"
        if phishing_probability >= 0.5
        else "LEGITIMATE"
    )

    return {
        "prediction": prediction,
        "legitimate_probability": round(
            legitimate_probability, 4
        ),
        "phishing_probability": round(
            phishing_probability, 4
        ),
        "warning": (
            "This model analyzes URL patterns. "
            "It cannot guarantee that a website is safe."
        ),
    }


# --------------------------------------------------
# URL EXTRACTION FROM TEXT
# --------------------------------------------------

def extract_urls_from_text(text: str):

    pattern = r"""(?:https?://|www\.)[^\s<>"']+"""

    matches = re.findall(
        pattern,
        text,
        flags=re.IGNORECASE
    )

    cleaned_urls = []

    for url in matches:

        url = url.rstrip(".,;:!?)]}\"'")

        if url.lower().startswith("www."):

            url = "https://" + url

        if url and url not in cleaned_urls:

            cleaned_urls.append(url)

    return cleaned_urls[:MAX_SCREENSHOT_URLS]


# --------------------------------------------------
# OCR SCREENSHOT PROCESSING
# --------------------------------------------------

def extract_text_from_image(image_bytes: bytes):

    try:

        image = Image.open(
            BytesIO(image_bytes)
        )

        image.verify()

        image = Image.open(
            BytesIO(image_bytes)
        )

        image = ImageOps.exif_transpose(image)
        image = image.convert("RGB")
        image = ImageOps.grayscale(image)

        extracted_text = pytesseract.image_to_string(
            image,
            lang="eng"
        )

        return extracted_text.strip()

    except pytesseract.TesseractNotFoundError:

        raise HTTPException(
            status_code=500,
            detail="Tesseract OCR engine was not found."
        )

    except pytesseract.TesseractError as error:

        raise HTTPException(
            status_code=500,
            detail=f"Tesseract OCR failed: {str(error)}"
        )

    except Exception as error:

        raise HTTPException(
            status_code=400,
            detail=f"Could not process screenshot: {str(error)}"
        )


# --------------------------------------------------
# HOME
# --------------------------------------------------

@app.get("/")
def home():

    return {
        "application": "ScamShield",
        "message": "ScamShield AI backend is running!",
        "version": "1.4.0",
        "message_detection": message_model is not None,
        "url_detection": url_model is not None,
        "qr_detection": True,
        "screenshot_detection": True,
        "voice_detection": transcribe_audio is not None,
        "voice_classifier_loaded": voice_classifier is not None,
    }


# --------------------------------------------------
# HEALTH CHECK
# --------------------------------------------------

@app.get("/health")
def health_check():

    return {
        "status": "healthy",
        "message_model_loaded": message_model is not None,
        "url_model_loaded": url_model is not None,
        "qr_scanner_available": True,
        "screenshot_scanner_available": True,
        "voice_scanner_available": transcribe_audio is not None,
        "voice_classifier_loaded": voice_classifier is not None,
        "device": str(DEVICE),
    }


# --------------------------------------------------
# MODEL INFORMATION
# --------------------------------------------------

@app.get("/model-info")
def model_info():

    return {
        "message_model": "DistilBERT",
        "url_model": "XGBoost",
        "qr_scanner": "OpenCV QRCodeDetector",
        "screenshot_scanner": "Tesseract OCR",
        "voice_scanner": "OpenAI Whisper Tiny",
        "voice_classifier": "ICFD-31k DistilBERT",
        "device": str(DEVICE),
        "message_model_loaded": message_model is not None,
        "url_model_loaded": url_model is not None,
        "voice_model_loaded": transcribe_audio is not None,
        "voice_classifier_loaded": voice_classifier is not None,
    }


# --------------------------------------------------
# MESSAGE SCANNER ENDPOINT
# --------------------------------------------------

@app.post("/predict/message")
def predict_message(request: MessageRequest):

    try:

        return analyze_message(request.text)

    except HTTPException:

        raise

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=f"Message prediction failed: {str(error)}"
        )


# --------------------------------------------------
# URL SCANNER ENDPOINT
# --------------------------------------------------

@app.post("/predict/url")
def predict_url(request: URLRequest):

    url = request.url.strip()

    if not url:

        raise HTTPException(
            status_code=400,
            detail="URL cannot be empty."
        )

    try:

        result = analyze_url(url)

        return {
            "url": url,
            **result,
        }

    except HTTPException:

        raise

    except (ValueError, KeyError) as error:

        raise HTTPException(
            status_code=400,
            detail=f"Invalid URL or URL features: {str(error)}"
        )

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=f"URL prediction failed: {str(error)}"
        )


# --------------------------------------------------
# QR CODE SCANNER ENDPOINT
# --------------------------------------------------

@app.post("/predict/qr")
async def predict_qr(file: UploadFile = File(...)):

    allowed_types = {
        "image/png",
        "image/jpeg",
        "image/jpg",
    }

    if file.content_type not in allowed_types:

        raise HTTPException(
            status_code=400,
            detail="Please upload a PNG or JPG image."
        )

    try:

        image_bytes = await file.read(
            MAX_IMAGE_SIZE + 1
        )

        if not image_bytes:

            raise HTTPException(
                status_code=400,
                detail="Uploaded image is empty."
            )

        if len(image_bytes) > MAX_IMAGE_SIZE:

            raise HTTPException(
                status_code=413,
                detail="Image is too large. Maximum size is 5 MB."
            )

        image_array = np.frombuffer(
            image_bytes,
            dtype=np.uint8
        )

        image = cv2.imdecode(
            image_array,
            cv2.IMREAD_COLOR
        )

        if image is None:

            raise HTTPException(
                status_code=400,
                detail="Invalid or unreadable image."
            )

        detector = cv2.QRCodeDetector()

        decoded_text, points, _ = detector.detectAndDecode(
            image
        )

        if not decoded_text:

            raise HTTPException(
                status_code=400,
                detail="No readable QR code found in this image."
            )

        decoded_text = decoded_text.strip()

        is_url = bool(
            re.match(
                r"^https?://",
                decoded_text,
                re.IGNORECASE
            )
        )

        if is_url:

            url_result = analyze_url(decoded_text)

            return {
                "qr_detected": True,
                "decoded_content": decoded_text,
                "content_type": "URL",
                "url_analysis": url_result,
                "warning": (
                    "The QR code contains a URL. "
                    "The link was analyzed but not opened."
                ),
            }

        return {
            "qr_detected": True,
            "decoded_content": decoded_text,
            "content_type": "TEXT",
            "warning": (
                "QR code text was decoded. "
                "Do not share passwords, OTPs or personal information "
                "with untrusted sources."
            ),
        }

    except HTTPException:

        raise

    except (ValueError, KeyError) as error:

        raise HTTPException(
            status_code=400,
            detail=f"Could not analyze decoded QR content: {str(error)}"
        )

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=f"QR scanning failed: {str(error)}"
        )

    finally:

        await file.close()


# --------------------------------------------------
# SCREENSHOT SCANNER ENDPOINT
# --------------------------------------------------

@app.post("/predict/screenshot")
async def predict_screenshot(file: UploadFile = File(...)):

    allowed_types = {
        "image/png",
        "image/jpeg",
        "image/jpg",
    }

    if file.content_type not in allowed_types:

        raise HTTPException(
            status_code=400,
            detail="Please upload a PNG or JPG screenshot."
        )

    try:

        image_bytes = await file.read(
            MAX_IMAGE_SIZE + 1
        )

        if not image_bytes:

            raise HTTPException(
                status_code=400,
                detail="Uploaded screenshot is empty."
            )

        if len(image_bytes) > MAX_IMAGE_SIZE:

            raise HTTPException(
                status_code=413,
                detail="Screenshot is too large. Maximum size is 5 MB."
            )

        extracted_text = extract_text_from_image(
            image_bytes
        )

        if not extracted_text:

            raise HTTPException(
                status_code=400,
                detail=(
                    "No readable text was found in this screenshot. "
                    "Please upload a clearer image."
                )
            )

        message_result = analyze_message(
            extracted_text
        )

        extracted_urls = extract_urls_from_text(
            extracted_text
        )

        url_results = []

        for url in extracted_urls:

            try:

                url_result = analyze_url(url)

                url_results.append({
                    "url": url,
                    **url_result,
                })

            except HTTPException as error:

                url_results.append({
                    "url": url,
                    "prediction": "ANALYSIS_UNAVAILABLE",
                    "error": error.detail,
                })

            except Exception as error:

                url_results.append({
                    "url": url,
                    "prediction": "ANALYSIS_FAILED",
                    "error": str(error),
                })

        return {
            "screenshot_processed": True,
            "filename": file.filename,
            "ocr_text": extracted_text,
            "message_analysis": message_result,
            "extracted_urls": extracted_urls,
            "url_analysis": url_results,
            "warning": (
                "Screenshot text was analyzed using AI. "
                "Extracted URLs were analyzed without opening them. "
                "Results are not a guarantee of safety."
            ),
        }

    except HTTPException:

        raise

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=f"Screenshot scanning failed: {str(error)}"
        )

    finally:

        await file.close()


# --------------------------------------------------
# VOICE SCANNER ENDPOINT
# --------------------------------------------------

@app.post("/predict/voice")
async def predict_voice(file: UploadFile = File(...)):

    if transcribe_audio is None:

        raise HTTPException(
            status_code=503,
            detail="Voice transcription model is not loaded."
        )

    if voice_classifier is None:

        raise HTTPException(
            status_code=503,
            detail="Voice scam classifier is not loaded."
        )

    filename = file.filename or "audio.wav"
    extension = Path(filename).suffix.lower()
    content_type = (file.content_type or "").lower()

    if extension not in ALLOWED_AUDIO_EXTENSIONS:

        raise HTTPException(
            status_code=400,
            detail=(
                "Unsupported audio format. "
                "Use WAV, MP3, M4A, OGG, WEBM or FLAC."
            )
        )

    if content_type not in ALLOWED_AUDIO_TYPES:

        raise HTTPException(
            status_code=400,
            detail="Unsupported audio content type."
        )

    temporary_path = None

    try:

        audio_bytes = await file.read(
            MAX_AUDIO_SIZE + 1
        )

        if not audio_bytes:

            raise HTTPException(
                status_code=400,
                detail="Uploaded audio file is empty."
            )

        if len(audio_bytes) > MAX_AUDIO_SIZE:

            raise HTTPException(
                status_code=413,
                detail="Audio file is too large. Maximum size is 15 MB."
            )

        # Save audio temporarily for Whisper.
        with tempfile.NamedTemporaryFile(
            suffix=extension,
            delete=False
        ) as temporary_file:

            temporary_file.write(audio_bytes)
            temporary_path = temporary_file.name

        # Convert speech into text.
        transcription = transcribe_audio(
            temporary_path
        )

        transcript = transcription.get(
            "transcript", ""
        ).strip()

        if not transcript:

            raise HTTPException(
                status_code=400,
                detail="No speech could be transcribed from this audio."
            )

        # Analyze spoken content using the dedicated voice classifier.
        voice_result = voice_classifier(transcript)

        # Extract and analyze URLs mentioned in speech.
        extracted_urls = extract_urls_from_text(
            transcript
        )

        url_results = []

        for url in extracted_urls:

            try:

                url_result = analyze_url(url)

                url_results.append({
                    "url": url,
                    **url_result,
                })

            except HTTPException as error:

                url_results.append({
                    "url": url,
                    "prediction": "ANALYSIS_UNAVAILABLE",
                    "error": error.detail,
                })

            except Exception as error:

                url_results.append({
                    "url": url,
                    "prediction": "ANALYSIS_FAILED",
                    "error": str(error),
                })

        return {
            "voice_processed": True,
            "filename": filename,
            "transcript": transcript,
            "detected_language": transcription.get(
                "language", "unknown"
            ),
            "transcription_model": transcription.get(
                "model", "unknown"
            ),
            "device": transcription.get(
                "device", "unknown"
            ),
            "message_analysis": voice_result,
            "extracted_urls": extracted_urls,
            "url_analysis": url_results,
            "warning": (
                "Voice content is analyzed using an experimental classifier "
                "trained on synthetic ICFD-31k conversations. "
                "Its predictions are not guaranteed to identify real-world scams. "
                "It does not detect cloned or AI-generated voices. "
                "The model has not been independently validated for Hindi or Marathi."
            ),
        }

    except HTTPException:

        raise

    except RuntimeError as error:

        raise HTTPException(
            status_code=500,
            detail=f"Voice transcription failed: {str(error)}"
        )

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=f"Voice scanning failed: {str(error)}"
        )

    finally:

        if temporary_path and Path(temporary_path).exists():

            Path(temporary_path).unlink()

        await file.close()
