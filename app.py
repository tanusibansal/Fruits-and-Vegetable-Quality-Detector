import gradio as gr
import cv2
import numpy as np
import os
import socket
import argparse
from src.detection import analyze_freshness

def run_detection(image, sensitivity):
    """
    Function to be called by Gradio interface.
    """
    if image is None:
        return "Please upload an image.", None
    
    # Analyze freshness with sensitivity
    status, details, viz = analyze_freshness(image, sensitivity)
    
    return details, viz

# Create Gradio interface
with gr.Blocks(title="Food Quality Detection System (AI Edition)") as demo:
    gr.Markdown("# Food Quality Detection System (AI Powered)")
    gr.Markdown("Using a ResNet18 model trained on 12,000 images to identify fresh vs rotten food.")
    
    with gr.Row():
        with gr.Column():
            food_input = gr.Image(label="Upload Food Image", type="numpy")
            sensitivity_slider = gr.Slider(minimum=0.1, maximum=2.0, value=1.0, label="Heuristic Sensitivity", info="Adjust how strictly the backup heuristic flags dark spots.")
            detect_btn = gr.Button("Analyze Quality", variant="primary")
            gr.Markdown("### Legend:")
            gr.Markdown("- <span style='color:red'>Red Highlights</span>: Detected Spoilage (Heuristic Backup)")
        
        with gr.Column():
            result_output = gr.Textbox(label="AI Analysis Results", lines=8)
            viz_output = gr.Image(label="Spoilage Heatmap")
    
    detect_btn.click(
        fn=run_detection,
        inputs=[food_input, sensitivity_slider],
        outputs=[result_output, viz_output]
    )

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Fruits and Vegetable Quality Detector web app.")
    parser.add_argument("--host", default="0.0.0.0", help="Host/IP to bind the server (default: 0.0.0.0)")
    parser.add_argument("--port", type=int, default=7873, help="Preferred port (default: 7873)")
    parser.add_argument("--port-search-range", type=int, default=20, help="How many ports to try if preferred port is busy")
    args = parser.parse_args()

    preferred_port = args.port
    selected_port = preferred_port

    # If preferred port is busy, pick the next free one so `python app.py` still works.
    for port in range(preferred_port, preferred_port + max(args.port_search_range, 1)):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            if sock.connect_ex(("127.0.0.1", port)) != 0:
                selected_port = port
                break

    if selected_port != preferred_port:
        print(f"Port {preferred_port} is busy. Starting on port {selected_port} instead.")

    print(f"Starting server on http://127.0.0.1:{selected_port}")
    demo.launch(server_name=args.host, server_port=selected_port, inbrowser=True)
