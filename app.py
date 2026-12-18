import gradio as gr
import torch
from TTS.api import TTS

# Use GPU if available, otherwise CPU
device = "cuda" if torch.cuda.is_available() else "cpu"
tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to(device)

def clone_voice(voice_file, script, language, speed):
    # Settings tuned for a more natural, expressive voice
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
    return out

app = gr.Interface(
    fn=clone_voice,
    inputs=[
        gr.Audio(type="filepath", label="Your voice sample (20-30 seconds, quiet room)"),
        gr.Textbox(lines=8, label="Script"),
        gr.Dropdown(["en", "hi"], value="hi", label="Language"),
        gr.Slider(0.8, 1.2, value=1.0, step=0.05, label="Speed"),
    ],
    outputs=gr.Audio(label="Voice-over"),
    title="Voice Clone",
    description="Use only your own voice or a voice you have permission to use.",
)

app.launch(share=True)
