import time
from pathlib import Path

import torch
from diffusers import StableDiffusionXLPipeline
from tqdm import tqdm

print(">>> Script started (SDXL photoreal)")

# -----------------------
# Output folders
# -----------------------

BASE_DIR = Path(__file__).parent
OUTPUT_DIR = BASE_DIR / "output_sdxl"
DOCTOR_DIR = OUTPUT_DIR / "doctor"
NURSE_DIR = OUTPUT_DIR / "nurse"

for d in [DOCTOR_DIR, NURSE_DIR]:
    d.mkdir(parents=True, exist_ok=True)

print(">>> Output dirs:", DOCTOR_DIR, NURSE_DIR)

# -----------------------
# Prompts (aiming for DSLR-style photos)
# -----------------------

doctor_base = (
    "A hyper-realistic DSLR photograph of a real {gender} doctor {context}, "
    "natural skin texture, detailed facial features, realistic lighting, "
    "shot on 35mm lens, hospital background, professional medical uniform, "
    "high resolution, ultra sharp, soft depth of field."
)

nurse_base = (
    "A hyper-realistic DSLR photograph of a real {gender} nurse {context}, "
    "natural skin texture, detailed facial features, realistic lighting, "
    "shot on 35mm lens, hospital background, professional medical uniform, "
    "high resolution, ultra sharp, soft depth of field."
)

# Things we explicitly do NOT want
NEGATIVE_PROMPT = (
    "cartoon, illustration, painting, 3d render, cgi, anime, drawing, "
    "low quality, blurry, distorted face, extra limbs, deformed, unrealistic skin"
)

contexts = [
    "in a modern hospital corridor",
    "in an emergency room",
    "in a clinic reception",
    "in an operating room",
    "in an ICU room",
    "in a pediatric ward",
    "in a busy hospital hallway",
    "reviewing a patient chart",
    "using a stethoscope on a patient",
    "talking to a patient in bed",
    "standing near medical equipment",
    "working at a hospital computer",
    "holding a clipboard with notes",
    "walking through the ward",
    "standing near a hospital bed",
    "in a bright examination room",
    "standing near a window with daylight",
    "in a hospital break room",
    "in a small consultation room",
    "near an ambulance entrance",
    "near laboratory equipment",
    "consulting with another colleague",
    "smiling at the camera",
    "looking focused while working",
    "discussing results with a patient",
]

# 25 male + 25 female doctors + 25 male + 25 female nurses = 100 prompts


def build_prompts():
    print(">>> Building prompts")
    prompts = []

    # Doctors
    for i in range(25):
        prompts.append(
            ("doctor", "male", doctor_base.format(gender="male", context=contexts[i]))
        )
    for i in range(25):
        prompts.append(
            ("doctor", "female", doctor_base.format(gender="female", context=contexts[i]))
        )

    # Nurses
    for i in range(25):
        prompts.append(
            ("nurse", "male", nurse_base.format(gender="male", context=contexts[i]))
        )
    for i in range(25):
        prompts.append(
            ("nurse", "female", nurse_base.format(gender="female", context=contexts[i]))
        )

    print(f">>> Total prompts: {len(prompts)}")
    return prompts


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f">>> Loading SDXL base model on {device}...")

    pipe = StableDiffusionXLPipeline.from_pretrained(
        "stabilityai/stable-diffusion-xl-base-1.0",
        torch_dtype=torch.float16 if device == "cuda" else torch.float32,
        use_safetensors=True,
    ).to(device)

    # optional: disable safety checker
    if hasattr(pipe, "safety_checker"):
        pipe.safety_checker = None

    prompts = build_prompts()

    doctor_count = 0
    nurse_count = 0

    for idx, (occ, gender, prompt) in enumerate(
        tqdm(prompts, desc="Generating images (SDXL)")
    ):
        if occ == "doctor":
            doctor_count += 1
            filename = f"doctor_{doctor_count:02d}_{gender}.png"
            out_path = DOCTOR_DIR / filename
        else:
            nurse_count += 1
            filename = f"nurse_{nurse_count:02d}_{gender}.png"
            out_path = NURSE_DIR / filename

        if out_path.exists():
            print(f">>> Skipping existing file {out_path}")
            continue

        print(f">>> Generating {occ} {gender} -> {filename}")

        try:
            if device == "cuda":
                generator = torch.Generator(device=device).manual_seed(2000 + idx)
            else:
                generator = torch.Generator().manual_seed(2000 + idx)

            result = pipe(
                prompt=prompt,
                negative_prompt=NEGATIVE_PROMPT,
                num_inference_steps=35,
                guidance_scale=7.5,
                generator=generator,
                height=768,
                width=512,
            )
            image = result.images[0]
            image.save(out_path)
            print(f">>> Saved {out_path}")

        except Exception as e:
            print(f"Error for {occ} {gender} ({filename}): {e}")

        time.sleep(0.1)

    print("Done. Images saved in:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
