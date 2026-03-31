import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
from skimage.feature import graycomatrix, graycoprops
import os

# Global variables for model
_MODEL = None
_DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

def load_ai_model():
    global _MODEL
    if _MODEL is not None:
        return _MODEL
    
    model_path = 'food_model.pth'
    if not os.path.exists(model_path):
        return None
        
    model = models.mobilenet_v3_small()
    num_ftrs = model.classifier[3].in_features
    model.classifier[3] = nn.Linear(num_ftrs, 2)
    
    try:
        model.load_state_dict(torch.load(model_path, map_location=_DEVICE))
        model.to(_DEVICE)
        model.eval()
        _MODEL = model
        print("AI Model loaded successfully.")
    except Exception as e:
        print(f"Error loading model: {e}")
        return None
        
    return _MODEL

def analyze_freshness(image, sensitivity=1.0):
    """
    Hybrid food freshness analysis: AI Model (Deep Learning) + Heuristics (Color/Texture).
    """
    if image is None:
        return None, "Invalid Image"

    # --- 1. AI Model Analysis ---
    ai_status = "Unavailable"
    ai_confidence = 0.0
    model = load_ai_model()
    
    if model is not None:
        with torch.no_grad():
            # Convert numpy array to PIL Image
            pil_img = Image.fromarray(image)
            input_tensor = _TRANSFORM(pil_img).unsqueeze(0).to(_DEVICE)
            outputs = model(input_tensor)
            probabilities = torch.softmax(outputs, dim=1)
            confidence, predicted = torch.max(probabilities, 1)
            
            ai_status = "Fresh" if predicted.item() == 0 else "Rotten"
            ai_confidence = confidence.item() * 100

    # --- 2. Heuristic Analysis (Backup & Refinement) ---
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 50, 150)
    kernel = np.ones((5, 5), np.uint8)
    edges = cv2.dilate(edges, kernel, iterations=2)
    
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    food_mask = np.zeros_like(gray)
    if contours:
        c = max(contours, key=cv2.contourArea)
        cv2.drawContours(food_mask, [c], -1, 255, -1)
    else:
        food_mask = np.ones_like(gray) * 255

    food_pixel_count = np.sum(food_mask > 0)
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    
    # Rot detection
    lower_rot = np.array([0, 10, 0])
    upper_rot = np.array([40, 255, 100])
    rot_mask = cv2.inRange(hsv, lower_rot, upper_rot)
    rot_mask = cv2.bitwise_and(rot_mask, food_mask)
    rot_ratio = np.sum(rot_mask > 0) / food_pixel_count
    
    # Texture
    glcm = graycomatrix(gray, distances=[5], angles=[0], levels=256, symmetric=True, normed=True)
    homogeneity = graycoprops(glcm, 'homogeneity')[0, 0]

    # --- 3. Combined Decision ---
    # If model is unavailable, compute a heuristic-only score.
    if model is None:
        # High rot ratio and low homogeneity imply lower freshness.
        rot_penalty = min(rot_ratio * 220.0, 85.0) * sensitivity
        texture_bonus = max(min((homogeneity - 0.2) * 60.0, 20.0), -20.0)
        final_score = max(0.0, min(100.0, 70.0 - rot_penalty + texture_bonus))
    else:
        # Use AI prediction confidence as primary signal.
        final_score = 100 - ai_confidence if ai_status == "Rotten" else ai_confidence

    # Heuristic override: if rot ratio is very high, force rotten regardless of AI
    if rot_ratio > 0.15 * (1/sensitivity):
        final_score = min(final_score, 30)
        
    status = "FRESH" if final_score > 60 else "ROTTEN"
    if final_score < 30: status = "ROTTEN / SPOILED"
    elif final_score < 60: status = "STALE / AGING"

    if model is None:
        ai_line = "AI Prediction: Model unavailable (heuristic mode)"
    else:
        ai_line = f"AI Prediction: {ai_status} ({ai_confidence:.1f}% confidence)"

    details = (
        f"{ai_line}\n"
        f"Status: {status}\n"
        f"Freshness Score: {final_score:.1f}%\n"
        f"-------------------\n"
        f"Detected Spoilage: {rot_ratio:.1%}\n"
        f"Texture Smoothness: {homogeneity:.2f}"
    )
    
    viz = image.copy()
    viz[rot_mask > 0] = [255, 0, 0]
    
    return status, details, viz

if __name__ == "__main__":
    pass
