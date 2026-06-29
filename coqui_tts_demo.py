"""
Coqui TTS demo for Emotion-Language-Model.

Requires Python 3.11.
Run:
  py -3.11 -m venv .venv311
  .venv311\Scripts\python.exe -m pip install --upgrade pip
  .venv311\Scripts\python.exe -m pip install TTS
  .venv311\Scripts\python.exe coqui_tts_demo.py
"""

from pathlib import Path
from TTS.api import TTS

OUTPUT = Path(__file__).with_name("coqui_tts_sample.wav")
MODEL = "tts_models/en/ljspeech/tacotron2-DDC"


def main() -> None:
    print("Loading Coqui TTS model:", MODEL)
    tts = TTS(model_name=MODEL)
    print("Synthesizing audio to:", OUTPUT)
    tts.tts_to_file(
        text=(
            "Hello, this is a Coqui TTS sample. "
            "The goal is to sound more natural and expressive."
        ),
        file_path=str(OUTPUT),
    )
    print("Done.")


if __name__ == "__main__":
    main()
