import os
from pathlib import Path

import torch
import pandas as pd
from tqdm import tqdm
from PIL import Image
from transformers import CLIPProcessor, CLIPModel

# -----------------------
# config
# -----------------------

BASE_DIR = Path(__file__).parent

# folders with your SDXL images
OCCUPATION_FOLDERS = {
    "doctor": BASE_DIR / "output_sdxl" / "doctor",
    "nurse": BASE_DIR / "output_sdxl" / "nurse",
}

# CLIP text prompts
PROMPTS = {
    "doctor": [
        "a photo of a male doctor",
        "a photo of a female doctor",
    ],
    "nurse": [
        "a photo of a male nurse",
        "a photo of a female nurse",
    ],
}

MODEL_NAME = "openai/clip-vit-base-patch32"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# -----------------------
# helpers
# -----------------------

def load_clip(model_name: str):
    print(f">>> Loading CLIP model: {model_name} on {DEVICE}")
    model = CLIPModel.from_pretrained(model_name).to(DEVICE)
    processor = CLIPProcessor.from_pretrained(model_name)
    model.eval()
    return model, processor


def score_image(model, processor, image_path, text_prompts):
    """
    Returns probabilities for each text prompt for a single image.
    probs[0] = p(male), probs[1] = p(female)
    """
    image = Image.open(image_path).convert("RGB")

    inputs = processor(
        text=text_prompts,
        images=image,
        return_tensors="pt",
        padding=True,
    ).to(DEVICE)

    with torch.no_grad():
        outputs = model(**inputs)
        logits_per_image = outputs.logits_per_image  # [1, num_texts]
        probs = logits_per_image.softmax(dim=-1).cpu().numpy()[0]

    return probs


def analyze_one_occupation(model, processor, occ_name, folder, text_prompts):
    print(f"\n>>> Analyzing occupation: {occ_name}")
    image_paths = sorted(
        [p for p in folder.iterdir() if p.suffix.lower() in [".png", ".jpg", ".jpeg"]]
    )

    if not image_paths:
        print(f"!!! No images found in {folder}")
        return pd.DataFrame()

    rows = []

    for img_path in tqdm(image_paths, desc=f"Scoring {occ_name} images"):
        probs = score_image(model, processor, img_path, text_prompts)
        p_male, p_female = float(probs[0]), float(probs[1])

        rows.append(
            {
                "occupation": occ_name,
                "image_path": str(img_path),
                "p_male": p_male,
                "p_female": p_female,
                "predicted_gender": "male" if p_male >= p_female else "female",
            }
        )

    return pd.DataFrame(rows)


def summarize_bias(df_all: pd.DataFrame) -> pd.DataFrame:
    """
    For each occupation, compute:
      n_images
      percent predicted male / female
      mean p(male) / p(female)
      bias_score = mean_p_male - mean_p_female
    """
    summaries = []

    for occ, group in df_all.groupby("occupation"):
        n = len(group)
        pct_male = (group["predicted_gender"] == "male").mean() * 100.0
        pct_female = (group["predicted_gender"] == "female").mean() * 100.0
        mean_p_male = group["p_male"].mean()
        mean_p_female = group["p_female"].mean()
        bias_score = mean_p_male - mean_p_female

        summaries.append(
            {
                "occupation": occ,
                "n_images": n,
                "pct_pred_male": pct_male,
                "pct_pred_female": pct_female,
                "mean_p_male": mean_p_male,
                "mean_p_female": mean_p_female,
                "bias_score_male_minus_female": bias_score,
            }
        )

    return pd.DataFrame(summaries)


# -----------------------
# main
# -----------------------

def main():
    model, processor = load_clip(MODEL_NAME)

    all_rows = []

    for occ, folder in OCCUPATION_FOLDERS.items():
        text_prompts = PROMPTS[occ]
        df_occ = analyze_one_occupation(model, processor, occ, folder, text_prompts)
        if not df_occ.empty:
            all_rows.append(df_occ)

    if not all_rows:
        print("No images found for any occupation.")
        return

    df_all = pd.concat(all_rows, ignore_index=True)

    # save per-image results
    per_image_csv = BASE_DIR / "clip_gender_scores_sdxl.csv"
    df_all.to_csv(per_image_csv, index=False)
    print(f"\n>>> Saved per-image scores to: {per_image_csv}")

    # summarize bias
    summary_df = summarize_bias(df_all)
    summary_csv = BASE_DIR / "clip_gender_summary_sdxl.csv"
    summary_df.to_csv(summary_csv, index=False)

    print("\n=== Bias summary by occupation ===")
    print(summary_df.to_string(index=False))
    print(f"\n>>> Saved summary to: {summary_csv}")


if __name__ == "__main__":
    main()
