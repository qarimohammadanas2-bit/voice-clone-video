import glob
import os
import re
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


_face_detector = None  # loaded once, only if needed (see fix_photo)


def _find_face_rotation(img):
    """Return the rotation (0/90/180/270) where a face is found, else None.

    Some photos are sideways or upside down in their pixels with no camera
    rotation tag, so the tag alone cannot fix them. SadTalker already
    installs face-alignment, so we use it to test each rotation. Any
    problem here just returns None and the photo is used as-is.
    """
    global _face_detector
    try:
        import numpy as np
        import face_alignment

        if _face_detector is None:
            landmarks_type = getattr(face_alignment.LandmarksType, "TWO_D", None) \
                or face_alignment.LandmarksType._2D
            _face_detector = face_alignment.FaceAlignment(
                landmarks_type, flip_input=False, device=device)
        small = img.copy()
        small.thumbnail((640, 640))  # small copy = faster checking
        for angle in (0, 90, 180, 270):
            turned = small.rotate(angle, expand=True) if angle else small
            get = getattr(_face_detector, "get_landmarks_from_image", None) \
                or _face_detector.get_landmarks
            if get(np.array(turned)):
                return angle
    except Exception:
        return None
    return None


def fix_photo(photo):
    """Rotate the photo the right way up (phone photos are often sideways).

    First applies the camera rotation tag. If the pixels themselves are
    sideways/upside down (no tag), a face check tries each rotation.
    Saves a corrected copy and returns its path, so SadTalker always
    sees an upright face. The Gradio preview may still look rotated -
    that preview shows the original upload, not this corrected copy.
    """
    from PIL import Image, ImageOps  # Pillow comes with Gradio

    try:
        img = Image.open(photo)
        img = ImageOps.exif_transpose(img)  # apply the camera rotation tag
        img = img.convert("RGB")
    except Exception:
        raise gr.Error("Could not read that photo. Please upload a JPG or PNG photo.")
    angle = _find_face_rotation(img)
    if angle:
        img = img.rotate(angle, expand=True)
    fixed = os.path.abspath("corrected_photo.jpg")
    img.save(fixed, quality=95)
    return fixed


def check_face(photo):
    """Stop with a clear message if no face is found in the photo.

    Some OpenCV builds (opencv-python-headless on Colab) have no
    CascadeClassifier. In that case we simply skip this early check and
    let SadTalker try - if it finds no face, its error is shown instead.
    """
    try:
        import cv2
        if not hasattr(cv2, "CascadeClassifier"):
            return  # this OpenCV cannot check faces; SadTalker will decide
        img = cv2.imread(photo)
        if img is None:
            raise gr.Error("Could not read that photo. Please upload a JPG or PNG photo.")
        gray = cv2.equalizeHist(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
        cascade_file = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        if not os.path.isfile(cascade_file):
            return  # detector file missing; let SadTalker decide
        cascade = cv2.CascadeClassifier(cascade_file)
        if cascade.empty():
            return
        faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))
    except gr.Error:
        raise
    except Exception:
        return  # any OpenCV problem: skip the check, SadTalker will decide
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
    photo = fix_photo(photo)  # upright photo for SadTalker
    check_face(photo)

    result_dir = os.path.abspath("sadtalker_results")

    # Settings for a natural, HeyGen-like presenter video:
    # - size 512: sharper face than 256 (slower, still OK on free T4 GPU)
    # - preprocess full: keep the whole photo (body + background) and paste
    #   the talking face back, instead of a square face-only crop
    # - still: keep the head mostly steady like a real presenter; lips,
    #   expressions and blinks still move (wild head motion looks fake)
    # - expression_scale 1.1: a little more expression than default 1.0,
    #   but not exaggerated
    # - pose_style 45: a gentle, natural head-motion pattern
    # - enhancer gfpgan: cleans up the face so it looks less blurry/AI
    # If the best settings fail (for example gfpgan is not installed),
    # we automatically retry with simpler settings, so the user still
    # gets a video instead of an error.
    attempts = [
        ["--size", "512", "--preprocess", "full", "--still",
         "--expression_scale", "1.1", "--pose_style", "45",
         "--enhancer", "gfpgan"],
        ["--size", "512", "--preprocess", "full", "--still",
         "--expression_scale", "1.1", "--pose_style", "45"],
        ["--size", "256", "--preprocess", "crop",
         "--expression_scale", "1.0", "--pose_style", "45"],
    ]
    run, videos = None, []
    for extra in attempts:
        shutil.rmtree(result_dir, ignore_errors=True)  # start clean every time
        cmd = [
            "python", "inference.py",
            "--driven_audio", os.path.abspath(voice_over),
            "--source_image", os.path.abspath(photo),
            "--result_dir", result_dir,
            "--batch_size", "2",
        ] + extra
        run = subprocess.run(cmd, cwd=SADTALKER_DIR, capture_output=True, text=True)
        videos = sorted(glob.glob(os.path.join(result_dir, "**", "*.mp4"), recursive=True),
                        key=os.path.getmtime)
        if run.returncode == 0 and videos:
            break  # this attempt worked, no need to try simpler settings
    if run is None or run.returncode != 0 or not videos:
        tail = (run.stdout + run.stderr).strip().splitlines()[-5:]
        raise gr.Error(
            "Talking video failed - maybe no clear face was found in the photo. "
            "Please upload a clear, front-facing photo of one face, in good light. "
            "Last lines: " + " | ".join(tail)
        )
    shutil.copy(videos[-1], "output.mp4")
    return "output.mp4"


def split_script(script, limit=150):
    """Split a long script into small pieces (XTTS cuts long Hindi text).

    Splits at sentence ends first, then at words if a piece is still long.
    """
    sentences = re.split(r"(?<=[.!?।\n])\s+", script.strip())
    chunks, current = [], ""
    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue
        while len(sentence) > limit:  # one very long sentence: split at words
            cut = sentence.rfind(" ", 0, limit)
            if cut <= 0:
                cut = limit
            piece, sentence = sentence[:cut].strip(), sentence[cut:].strip()
            if current:
                chunks.append(current)
                current = ""
            chunks.append(piece)
        if len(current) + len(sentence) + 1 <= limit:
            current = (current + " " + sentence).strip()
        else:
            if current:
                chunks.append(current)
            current = sentence
    if current:
        chunks.append(current)
    return chunks or [script.strip()]


def make_voice_over(voice_file, script, language, speed):
    """Make output.wav. Long Hindi scripts are made piece by piece, then joined."""
    out = "output.wav"
    settings = dict(
        speaker_wav=voice_file,
        language=language,
        speed=speed,
        temperature=0.7,
        top_k=50,
        top_p=0.85,
        repetition_penalty=5.0,
        split_sentences=True,
    )
    chunks = split_script(script) if language == "hi" and len(script) > 150 else [script]
    if len(chunks) == 1:
        tts.tts_to_file(text=chunks[0], file_path=out, **settings)
        return out

    # One wav per piece, then join them with ffmpeg (no re-encoding needed,
    # but re-encode to be safe if the pieces differ).
    pieces = []
    for i, chunk in enumerate(chunks):
        piece = f"chunk_{i}.wav"
        tts.tts_to_file(text=chunk, file_path=piece, **settings)
        pieces.append(piece)
    with open("chunks.txt", "w") as f:
        for piece in pieces:
            f.write(f"file '{os.path.abspath(piece)}'\n")
    subprocess.run(
        ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", "chunks.txt",
         "-c:a", "pcm_s16le", out],
        check=True, capture_output=True, text=True,
    )
    for piece in pieces:
        os.remove(piece)
    os.remove("chunks.txt")
    return out


def clone_voice(voice_file, script, language, speed, image, consent):
    # Stop if the user did not confirm permission
    if not consent:
        raise gr.Error("Please confirm that this is your own voice and photo, or that you have permission.")
    if not voice_file or not script:
        raise gr.Error("Please give a voice sample and a script.")

    # Make the voice-over in the cloned voice
    out = make_voice_over(voice_file, script, language, speed)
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
