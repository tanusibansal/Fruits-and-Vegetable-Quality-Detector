# Fruits and Vegetable Quality Detector

AI-powered freshness detection for fruits and vegetables using a ResNet18 classifier, with a Gradio web interface for image-based analysis.

## Features

- Binary quality classification: `Fresh` vs `Rotten`
- Training pipeline for custom dataset retraining
- Gradio web app for interactive image upload and analysis
- Heuristic spoilage visualization overlay for additional interpretability

## Project Structure

```text
Fruits and Vegetable Quality Detector/
├── app.py                               # Gradio app entry point
├── train_model.py                       # Model training script
├── requirements.txt                     # Python dependencies
├── src/
│   ├── __init__.py
│   └── detection.py                     # Inference + heuristic analysis
# (model weights are not committed to GitHub; generate locally via training)
├── fresh-food.jpg                       # Example image
├── rotten-food.jpg                      # Example image
└── Fruits_Vegetables_Dataset(12000)/    # Dataset root
    ├── Fruits/
    └── Vegetables/
```

## Prerequisites

- Windows, macOS, or Linux
- Python 3.10+ (3.11 recommended for best package compatibility)
- `pip` installed and available in terminal

## 1) Environment Setup

From the project root:

```bash
python -m venv .venv
```

Activate the virtual environment:

- **Windows (PowerShell)**
  ```powershell
  .\.venv\Scripts\Activate.ps1
  ```
- **Windows (CMD)**
  ```cmd
  .venv\Scripts\activate.bat
  ```
- **macOS/Linux**
  ```bash
  source .venv/bin/activate
  ```

## 2) Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

## 3) Dataset Configuration

The training script expects this dataset layout:

```text
Fruits_Vegetables_Dataset(12000)/
├── Fruits/
│   ├── FreshApple/
│   ├── RottenApple/
│   └── ...
└── Vegetables/
    ├── FreshTomato/
    ├── RottenTomato/
    └── ...
```

### Important

`train_model.py` currently uses a hardcoded dataset path in `DATASET_ROOT`.  
Before training, open `train_model.py` and verify that `DATASET_ROOT` matches your local machine path.

## 4) Train the Model

Run from project root:

```bash
python train_model.py
```

Training output:

- Creates `training_data/` as an internal training workspace
- Saves best checkpoint to `food_model_best.pth`
- Saves deployment model to `food_model.pth`
- Writes class names to `classes.txt`

## 5) Run the Application

If `food_model.pth` does not exist yet, run training first:

```bash
python train_model.py
```

Start the Gradio app:

```bash
python app.py
```

Run with explicit CLI options (recommended for evaluators):

```bash
python app.py --host 0.0.0.0 --port 7873
```

If that port is occupied, the app automatically falls back to the next free port and prints it in the terminal.
The default command also auto-opens the app in your browser.

Then open:

- Local URL shown in terminal, e.g. [http://localhost:7873](http://localhost:7873)

## 6) How to Use

1. Open the app in browser.
2. Upload a fruit/vegetable image.
3. Adjust `Heuristic Sensitivity` if needed.
4. Click `Analyze Quality`.
5. Review:
   - AI prediction and confidence
   - freshness score
   - spoilage heatmap overlay

## Troubleshooting

- **`ModuleNotFoundError`**: Re-activate `.venv` and run `pip install -r requirements.txt`.
- **App does not start on port 7873**: close other process using that port, then rerun `python app.py`.
- **Low accuracy on your custom images**:
  - ensure dataset classes are balanced
  - retrain with clean, diverse images
  - keep camera conditions similar between train/test data

## Notes for GitHub Submission

- Do not commit large local artifacts (`.venv`, cache folders, temp logs).
- Keep `README.md`, `requirements.txt`, and source code updated.
- If dataset is too large for GitHub, host it externally and add download instructions.
