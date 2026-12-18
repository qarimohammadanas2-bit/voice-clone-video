import subprocess
import gradio as gr
import torch
from TTS.api import TTS

# Use GPU if available, otherwise CPU
device = "cuda" if torch.cuda.is_available() else "cpu"
tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to(device)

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
    # If an image is given, make an MP4 video with the voice-over
    video = None
    if image:
        video = "output.mp4"
        subprocess.run([
            "ffmpeg", "-y", "-loop", "1", "-i", image, "-i", out,
            "-c:v", "libx264", "-tune", "stillimage", "-c:a", "aac",
            "-pix_fmt", "yuv420p",
            "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2",
            "-shortest", video,
        ], check=True)
    return out, video

app = gr.Interface(
    fn=clone_voice,
    inputs=[
        gr.Audio(type="filepath", label="Your voice sample (20-30 seconds)"),
        gr.Textbox(lines=8, label="Script"),
        gr.Dropdown(["en", "hi"], value="hi", label="Language"),
        gr.Slider(0.8, 1.2, value=1.0, step=0.05, label="Speed"),
        gr.Image(type="filepath", label="Image for video (optional)"),
        gr.Checkbox(label="I confirm this is my own voice and photo, or I have permission to use them"),
    ],
    outputs=[
        gr.Audio(label="Voice-over"),
        gr.Video(label="Video"),
    ],
    title="Voice Clone Video",
    description="Use only your own voice and photo, or ones you have permission to use.",
)

app.launch(share=True)
