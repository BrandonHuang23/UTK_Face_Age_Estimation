import os
import torch
import pandas as pd
from PIL import Image
from model import AgeCNN, get_transform

def main():
    # Device configuration
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Paths
    script_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(script_dir, "best_age_cnn.pth")
    input_dir  = os.path.join(script_dir, "new_faces")  # folder of new images
    output_csv = os.path.join(script_dir, "new_faces_predictions.csv")

    # Load model
    model = AgeCNN().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    # Preprocessing transform
    transform = get_transform()

    # Inference loop
    predictions = []
    for fname in sorted(os.listdir(input_dir)):
        if not fname.lower().endswith(('.jpg', '.jpeg', '.png')):
            continue
        img_path = os.path.join(input_dir, fname)
        img = Image.open(img_path).convert('RGB')
        tensor = transform(img).unsqueeze(0).to(device)
        with torch.no_grad():
            pred_age = model(tensor).item()
        predictions.append({
            'filename': fname,
            'predicted_age': round(pred_age, 2)
        })

    # Save results
    df = pd.DataFrame(predictions)
    df.to_csv(output_csv, index=False)
    print(f"Saved predictions for {len(predictions)} images to {output_csv}")

if __name__ == "__main__":
    main()
