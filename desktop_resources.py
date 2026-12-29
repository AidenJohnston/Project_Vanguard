from pathlib import Path

# PyInstaller sets __file__ inside the extracted bundle. Keep the same
# resource layout in the checkout and in the bundle.
RESOURCE_ROOT = Path(__file__).resolve().parent
MODEL_RESOURCE = Path("backend/model/model.keras")
SCALER_RESOURCE = Path("backend/scaler/scaler.pkl")
