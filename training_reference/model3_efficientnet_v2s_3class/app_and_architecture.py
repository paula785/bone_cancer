
import spaces
import json
from pathlib import Path

import gradio as gr
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt

from PIL import Image
from torchvision import transforms
from torchvision.models import efficientnet_v2_s

BASE_DIR = Path(__file__).resolve().parent
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

with open(BASE_DIR / "metadata_config.json") as f:
    CONFIG = json.load(f)

CLASS_NAMES = CONFIG["class_names"]
FEATURE_NAMES = CONFIG["feature_names"]
IMAGE_SIZE = CONFIG["image_size"]

BONES = ["hand", "ulna", "radius", "humerus", "foot", "tibia", "fibula", "femur", "hip bone"]
JOINTS = ["ankle-joint", "knee-joint", "hip-joint", "wrist-joint", "elbow-joint", "shoulder-joint"]
REGIONS = ["upper limb", "lower limb", "pelvis"]
VIEWS = ["frontal", "lateral", "oblique"]

TRANSFORM = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

class E1Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = efficientnet_v2_s(weights=None)
        self.backbone.classifier = nn.Identity()
        self.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(1280, 3)
        )

    def forward(self, image):
        return self.classifier(self.backbone(image))


class E2Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = efficientnet_v2_s(weights=None)
        self.backbone.classifier = nn.Identity()
        self.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(1280, 3)
        )

    def forward(self, image):
        return self.classifier(self.backbone(image))


class E3Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = efficientnet_v2_s(weights=None)
        self.backbone.classifier = nn.Identity()

        self.metadata_mlp = nn.Sequential(
            nn.Linear(27, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 32),
            nn.ReLU()
        )

        self.classifier = nn.Sequential(
            nn.Linear(1312, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 3)
        )

    def forward(self, image, metadata):
        image_features = self.backbone(image)
        metadata_features = self.metadata_mlp(metadata)
        fused_features = torch.cat(
            [image_features, metadata_features], dim=1
        )
        return self.classifier(fused_features)


MODELS = {}

definitions = [
    ("E1 - Weighted Cross-Entropy", E1Model(), "e1_image_only.pth"),
    ("E2 - Focal Loss", E2Model(), "e2_focal_loss.pth"),
    ("E3 - Image + Metadata", E3Model(), "e3_roi_metadata.pth")
]

for name, model, filename in definitions:
    checkpoint_path = BASE_DIR / filename

    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Missing checkpoint: {filename}")

    state = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True
    )

    model.load_state_dict(state)
    model.to(DEVICE)
    model.eval()
    MODELS[name] = model


def create_metadata(age, gender, center, bone, joint, region, view):
    values = {
        "age_scaled": (
            age - CONFIG["age_scaler_mean"]
        ) / CONFIG["age_scaler_scale"],

        "gender_M": int(gender == "M"),
        "gender_F": int(gender == "F"),

        "center_1": int(center == 1),
        "center_2": int(center == 2),
        "center_3": int(center == 3)
    }

    for feature in CONFIG["anatomical_columns"]:
        values[feature] = int(
            feature in [bone, joint, region, view]
        )

    return np.array(
        [values[name] for name in FEATURE_NAMES],
        dtype=np.float32
    )


def generate_gradcam(model, image_tensor, metadata=None):
    activations = {}
    gradients = {}

    target_layer = model.backbone.features[-1]

    def hook_fn(module, inputs, output):
        activations["value"] = output
        output.register_hook(
            lambda grad: gradients.update({"value": grad})
        )

    hook = target_layer.register_forward_hook(hook_fn)

    model.zero_grad(set_to_none=True)

    image = image_tensor.unsqueeze(0).to(DEVICE)

    try:
        with torch.enable_grad():
            if metadata is None:
                logits = model(image)
            else:
                meta = torch.tensor(
                    metadata.reshape(1, -1),
                    dtype=torch.float32,
                    device=DEVICE
                )
                logits = model(image, meta)

            target_class = logits.argmax(dim=1).item()
            logits[0, target_class].backward()

        weights = gradients["value"].mean(
            dim=(2, 3),
            keepdim=True
        )

        cam = F.relu(
            (weights * activations["value"]).sum(dim=1)
        )

        cam = F.interpolate(
            cam.unsqueeze(1),
            size=(IMAGE_SIZE, IMAGE_SIZE),
            mode="bilinear",
            align_corners=False
        )

        cam = cam.squeeze().detach().cpu().numpy()

        cam = (
            (cam - cam.min()) /
            (cam.max() - cam.min() + 1e-8)
        )

        return cam

    finally:
        hook.remove()
        model.zero_grad(set_to_none=True)


@spaces.GPU(duration=60)
def analyze(
    image,
    input_mode,
    age,
    gender,
    center,
    bone,
    joint,
    region,
    view,
    model_choice,
    show_gradcam
):
    if image is None:
        raise gr.Error("Please upload an X-ray image.")

    original = Image.fromarray(
        np.asarray(image).astype(np.uint8)
    ).convert("RGB")

    image_tensor = TRANSFORM(original)
    image_batch = image_tensor.unsqueeze(0).to(DEVICE)

    metadata = create_metadata(
        int(age),
        gender,
        int(center),
        None if bone == "Not specified" else bone,
        None if joint == "Not specified" else joint,
        None if region == "Not specified" else region,
        view
    )

    if model_choice == "Compare all three models":
        selected = list(MODELS.items())
    else:
        selected = [
            (model_choice, MODELS[model_choice])
        ]

    prediction_table = []
    explanation_images = []

    for name, model in selected:
        meta_batch = torch.tensor(
            metadata.reshape(1, -1),
            dtype=torch.float32,
            device=DEVICE
        )

        with torch.no_grad():
            if name.startswith("E3"):
                logits = model(image_batch, meta_batch)
            else:
                logits = model(image_batch)

            probabilities = torch.softmax(
                logits, dim=1
            )[0].cpu().numpy()

        prediction = int(np.argmax(probabilities))

        prediction_table.append([
            name,
            CLASS_NAMES[prediction],
            f"{probabilities[prediction]:.2%}",
            f"{probabilities[0]:.2%}",
            f"{probabilities[1]:.2%}",
            f"{probabilities[2]:.2%}"
        ])

        if show_gradcam:
            cam = generate_gradcam(
                model,
                image_tensor,
                metadata if name.startswith("E3") else None
            )

            rgb = np.asarray(
                original.resize((IMAGE_SIZE, IMAGE_SIZE))
            ).astype(np.float32) / 255.0

            fig, ax = plt.subplots(figsize=(6, 5))
            ax.imshow(rgb)
            ax.imshow(cam, cmap="jet", alpha=0.4)
            ax.axis("off")
            ax.set_title(name)
            fig.tight_layout()
            fig.canvas.draw()

            rendered = np.asarray(
                fig.canvas.buffer_rgba()
            )[:, :, :3].copy()

            plt.close(fig)

            explanation_images.append((rendered, name))

    if input_mode == "Full radiograph":
        warning = (
            "Full radiograph selected. Tumor training images used "
            "annotation-derived ROI crops; predictions may be affected "
            "by this input difference. No automatic lesion detector is included."
        )
    else:
        warning = (
            "Manually cropped ROI selected. "
            "The application does not automatically locate lesions."
        )

    return prediction_table, warning, explanation_images


with gr.Blocks(title="Bone Tumor Risk Assessment") as demo:

    gr.Markdown("# Bone Tumor Risk Assessment")

    gr.Markdown(
        "Explainable AI research prototype using BTXRD radiographs."
    )

    gr.Markdown(
        "**Research prototype only. Not a medical diagnostic device. "
        "Do not use for clinical decisions.**"
    )

    with gr.Row():

        with gr.Column():
            image = gr.Image(
                label="Upload X-ray",
                type="numpy"
            )

            input_mode = gr.Radio(
                ["Manually cropped tumor ROI"],
                value="Manually cropped tumor ROI",
                label="Image input mode"
            )

        with gr.Column():
            age = gr.Slider(
                1, 120,
                value=35,
                step=1,
                label="Age"
            )

            gender = gr.Radio(
                ["M", "F"],
                value="M",
                label="Gender"
            )

            center = gr.Dropdown(
                [1, 2, 3],
                value=1,
                label="Center"
            )

            bone = gr.Dropdown(
                ["Not specified"] + BONES,
                value="Not specified",
                label="Bone"
            )

            joint = gr.Dropdown(
                ["Not specified"] + JOINTS,
                value="Not specified",
                label="Joint"
            )

            region = gr.Dropdown(
                ["Not specified"] + REGIONS,
                value="Not specified",
                label="Region"
            )

            view = gr.Dropdown(
                VIEWS,
                value="frontal",
                label="X-ray view"
            )

    model_choice = gr.Dropdown(
        [
            "Compare all three models",
            "E1 - Weighted Cross-Entropy",
            "E2 - Focal Loss",
            "E3 - Image + Metadata"
        ],
        value="Compare all three models",
        label="Model selection"
    )

    show_gradcam = gr.Checkbox(
        value=True,
        label="Generate Grad-CAM explanations"
    )

    analyze_button = gr.Button(
        "Analyze X-ray",
        variant="primary"
    )

    results = gr.Dataframe(
        headers=[
            "Model",
            "Prediction",
            "Confidence",
            "Normal",
            "Benign",
            "Malignant"
        ],
        datatype=[
            "str",
            "str",
            "str",
            "str",
            "str",
            "str"
        ],
        label="Prediction Results",
        interactive=False,
        wrap=True
    )

    warning = gr.Textbox(
        label="Input notes",
        interactive=False
    )

    explanations = gr.Gallery(
        label="Grad-CAM explanations",
        columns=3,
        height="auto"
    )

    analyze_button.click(
        analyze,
        inputs=[
            image,
            input_mode,
            age,
            gender,
            center,
            bone,
            joint,
            region,
            view,
            model_choice,
            show_gradcam
        ],
        outputs=[
            results,
            warning,
            explanations
        ]
    )

    gr.Markdown(
        "Predictions are experimental model outputs, not diagnoses. "
        "Consult a qualified medical professional."
    )


if __name__ == "__main__":
    demo.launch()
