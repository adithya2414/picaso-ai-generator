# app.py
import torch
import gradio as gr
from diffusers import StableDiffusionPipeline

MODEL_NAME = "runwayml/stable-diffusion-v1-5"

# Load model
device = "cuda" if torch.cuda.is_available() else "cpu"
pipe = StableDiffusionPipeline.from_pretrained(
    MODEL_NAME,
    torch_dtype=torch.float16 if device == "cuda" else torch.float32,
)
pipe = pipe.to(device)

def generate(prompt, steps, guidance):
    with torch.autocast(device if device == "cuda" else "cpu"):
        image = pipe(prompt, num_inference_steps=steps, guidance_scale=guidance).images[0]
    return image

# Build Gradio UI
title = "🎨 PicassoAI - Offline + Online AI Image Generator"
description = """
Generate stunning AI Art using Stable Diffusion.  
Powered by PyTorch + Diffusers + Gradio.
"""

demo = gr.Interface(
    fn=generate,
    inputs=[
        gr.Textbox(label="Prompt", placeholder="A man crying under a streetlight in rain..."),
        gr.Slider(10, 50, value=25, step=1, label="Inference Steps"),
        gr.Slider(1.0, 15.0, value=7.5, step=0.5, label="Guidance Scale"),
    ],
    outputs=gr.Image(label="Generated Image"),
    title=title,
    description=description,
)

demo.launch()
