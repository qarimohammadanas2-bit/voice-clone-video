import gradio as gr
import torch
from TTS.api import TTS

# Use GPU if available (Colab gives free GPU), otherwise CPU
device = "cuda" if torch.cuda.is_available() else "cpu"

# Load the voice clone model (downloads the first time)
tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to(device)

def clone_voice(voice_file, script, language):
    # Make a voice-over in the voice of the uploaded sample
    out = "output.wav"
    tts.tts_to_file(
        text=script,
        speaker_wav=voice_file,
        language=language,
        file_path=out,
    )
    return out

app = gr.Interface(
    fn=clone_voice,
    inputs=[
        gr.Audio(type="filepath", label="Your voice sample (10-30 seconds)"),
        gr.Textbox(lines=5, label="Script"),
        gr.Dropdown(["en", "hi"], value="en", label="Language"),
    ],
    outputs=gr.Audio(label="Voice-over"),
    title="Voice Clone",
    description="Use only your own voice or a voice you have permission to use.",
)

app.launch(share=True)
