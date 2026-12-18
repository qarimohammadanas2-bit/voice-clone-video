import glob
import os
import shutil
import subprocess
import gradio as gr
import torch
from TTS.api import TTS

# Use GPU if available, otherwise CPU
device = "cuda" if torch.cuda.is_available() else "cpu"
tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to(device)

# SadTalker (free, open-source) makes a photo talk: lips + head move.
# The Colab notebook clones it into a folder named "SadTalker" next to app.py.
SADTALKER_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "SadTalker")


def check_face(photo):
    """Stop with a clear message if no face is found in the photo."""
    import cv2  # imported here so the app still starts without OpenCV

    img = cv2.imread(photo)
    if img is None:
        raise gr.Error("Could not read that photo. Please upload a JPG or PNG photo.")
    gray = cv2.equalizeHist(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )
    faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))
    if len(faces) == 0:
        raise gr.Error(
            "No face found in this photo. Please upload a clear, front-facing "
            "photo of one face, in good light."
        )


def make_talking_video(photo, voice_over):
    """Animate the photo with SadTalker so the lips and head move with the voice."""
    if not os.path.isdir(SADTALKER_DIR):
        raise gr.Error(
            "Talking-photo model (SadTalker) is not installed. "
            "Please run the Colab notebook cells first."
        )
    check_face(photo)

    result_dir = os.path.abspath("sadtalker_results")
    shutil.rmtree(result_dir, ignore_errors=True)  # start clean every time
    cmd = [
        "python", "inference.py",
        "--driven_audio", os.path.abspath(voice_over),
        "--source_image", os.path.abspath(photo),
        "--result_dir", result_dir,
        "--size", "256",          # 256 is fastest and most reliable on free Colab GPU
        "--preprocess", "crop",   # crop to the face, so the head can move naturally
    ]
    run = subprocess.run(cmd, cwd=SADTALKER_DIR, capture_output=True, text=True)
    videos = sorted(glob.glob(os.path.join(result_dir, "**", "*.mp4"), recursive=True),
                    key=os.path.getmtime)
    if run.returncode != 0 or not videos:
        tail = (run.stdout + run.stderr).strip().splitlines()[-5:]
        raise gr.Error("Talking video failed. Last lines: " + " | ".join(tail))
    shutil.copy(videos[-1], "output.mp4")
    return "output.mp4"


def clone_voice(voice_file, script, language, speed, image, consent):
    # Stop if the user did not confirm permission
    if not consent:
        raise gr.Error("Please confirm that this is your own voice and photo, or that you have permission.")
    if not voice_file or not script:
        raise gr.Error("Please give a voice sample and a script.")

    # Make the voice-over in the cloned voice
    out = "output.wav"
    tts.tts_to_file(
        text=script,
        speaker_wav=voice_file,
        language=language,
        file_path=out,
        speed=speed,
        temperature=0.7,
        top_k=50,
        top_p=0.85,
        repetition_penalty=5.0,
        split_sentences=True,
    )
    # If a face photo is given, make a talking-photo MP4 (lips + head move).
    # This can take a few minutes on a free Colab GPU - please wait.
    video = make_talking_video(image, out) if image else None
    return out, video

app = gr.Interface(
    fn=clone_voice,
    inputs=[
        gr.Audio(type="filepath", label="Your voice sample (20-30 seconds)"),
        gr.Textbox(lines=8, label="Script"),
        gr.Dropdown(["en", "hi"], value="hi", label="Language"),
        gr.Slider(0.8, 1.2, value=1.0, step=0.05, label="Speed"),
        gr.Image(type="filepath", label="Your face photo for talking video (optional)"),
        gr.Checkbox(label="I confirm this is my own voice and photo, or I have permission to use them"),
    ],
    outputs=[
        gr.Audio(label="Voice-over"),
        gr.Video(label="Talking video"),
    ],
    title="Voice Clone Video",
    description="Use only your own voice and photo, or ones you have permission to use. "
                "Give a clear front-facing face photo and it will talk with your voice.",
)

app.launch(share=True)
