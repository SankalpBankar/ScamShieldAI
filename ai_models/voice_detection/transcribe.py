
import whisper
import torch
import os


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

MODEL_NAME = "tiny"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# --------------------------------------------------
# LOAD WHISPER MODEL
# --------------------------------------------------

print(f"Loading Whisper model: {MODEL_NAME}")
print(f"Using device: {DEVICE}")

model = whisper.load_model(
    MODEL_NAME,
    device=DEVICE
)

print("Whisper model loaded successfully!")


# --------------------------------------------------
# AUDIO TRANSCRIPTION
# --------------------------------------------------

def transcribe_audio(audio_path):

    """
    Convert an audio recording into text using Whisper.

    Parameters:
        audio_path (str): Path to the audio file.

    Returns:
        dict: Transcription result.
    """

    if not os.path.exists(audio_path):

        raise FileNotFoundError(
            f"Audio file not found: {audio_path}"
        )

    if not os.path.isfile(audio_path):

        raise ValueError(
            "The provided audio path is not a file."
        )

    try:

        result = model.transcribe(
            audio_path,
            fp16=(DEVICE == "cuda"),
            verbose=False
        )

        transcript = result.get("text", "").strip()

        return {
            "success": True,
            "transcript": transcript,
            "language": result.get("language", "unknown"),
            "device": DEVICE,
            "model": MODEL_NAME
        }

    except Exception as error:

        raise RuntimeError(
            f"Audio transcription failed: {error}"
        ) from error
