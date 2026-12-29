AI-POWERED AUDIO FORENSIC INVESTIGATION SYSTEM (CDS-331-FP)
K.K. Wagh Arts, Commerce, Science & Computer Science College, Nashik (SPPU)
T.Y.B.Sc. (Cyber and Digital Science) Sem-V — Academic Year 2026-27

INSTALL (Windows / VS Code)
1. Ensure app.py, requirements.txt, and .streamlit/config.toml are in the project folder.
2. Use Python 3.11 or 3.12 (64-bit) virtual environment:
   py -3.12 -m venv .venv
   .venv\Scripts\activate
3. Install dependencies:
   python -m pip install -r requirements.txt
4. Run app:
   python -m streamlit run app.py

UPLOAD & SETTINGS
- MP3 and WAV supported; max 50 MB (.streamlit/config.toml sets maxUploadSize = 50 and dark theme).
- MP3 requires FFmpeg installed and added to PATH.

OPTIONAL TRANSCRIPTION
python -m pip install faster-whisper
Uses Whisper `small` (CPU/int8) for Marathi transcription.

OPTIONAL DIARIZATION
Requires compatible PyTorch, pyannote.audio, model access, and a Hugging Face token.