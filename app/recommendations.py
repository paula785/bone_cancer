"""Educational oncology & orthopedic decision support per BTXRD bone tumor class."""

from __future__ import annotations

CLASS_NAMES = ["Normal", "Benign", "Malignant"]

MEDICAL_DISCLAIMER = (
    "Educational & research prototype only — NOT a medical device. "
    "Automated bone tumor detection, segmentation, and Grad-CAM++ visualizations are not "
    "clinically validated and must not be used for cancer diagnosis or treatment decisions."
)

_RECOMMENDATIONS: dict[int, dict] = {
    0: {
        "class_idx": 0,
        "class_name": "Normal",
        "clinical_title": "No Focal Bone Tumor Detected on Radiograph",
        "urgency_badge": "Routine Follow-Up",
        "severity_color": "#10b981",
        "radiographic_features": [
            "Continuous, intact cortical bone margins without focal cortical destruction.",
            "Uniform medullary and trabecular bone density without permeative osteolytic or blastic lesions.",
            "No aggressive periosteal reaction (no Codman triangle or sunburst spiculation) or soft-tissue mass.",
        ],
        "diagnostic_workup": [
            "Correlate radiographic findings with patient symptoms (night pain, localized swelling, trauma history).",
            "If persistent localized bone pain remains unexplained, consider clinical re-examination or MRI to exclude occult marrow pathology.",
        ],
        "oncology_orthopedic_guidance": [
            "No bone neoplasm-specific intervention indicated from this radiograph alone.",
            "Routine musculoskeletal follow-up if clinical symptoms persist or worsen.",
        ],
    },
    1: {
        "class_idx": 1,
        "class_name": "Benign",
        "clinical_title": "Benign Primary Bone Tumor Pattern Suspected",
        "urgency_badge": "Orthopedic Specialist Consultation",
        "severity_color": "#f59e0b",
        "radiographic_features": [
            "Well-demarcated geographic bone lesion with a narrow zone of transition.",
            "Often bordered by a thin sclerotic rim or pedunculated/sessile bony stalk (e.g., osteochondroma, simple bone cyst, enchondroma, or giant cell tumor).",
            "Typically preserves surrounding soft-tissue planes without aggressive periosteal elevation.",
        ],
        "diagnostic_workup": [
            "Orthopedic or musculoskeletal radiology review of orthogonal views (frontal & lateral radiographs).",
            "Cross-sectional MRI or CT if cortical thinning raises concern for pathological fracture or locally aggressive benign lesion (such as Giant Cell Tumor).",
        ],
        "oncology_orthopedic_guidance": [
            "Refer to an orthopedic specialist for lesion characterization and fracture-risk assessment.",
            "Management typically ranges from periodic serial X-ray surveillance to curettage/excision if symptomatic or structurally unstable.",
        ],
    },
    2: {
        "class_idx": 2,
        "class_name": "Malignant",
        "clinical_title": "Malignant Primary Bone Cancer Pattern Suspected (e.g., Osteosarcoma)",
        "urgency_badge": "Urgent Musculoskeletal Oncology Referral",
        "severity_color": "#f43f5e",
        "radiographic_features": [
            "Ill-defined, wide zone of transition with permeative or moth-eaten osteolytic / mixed sclerotic bone destruction.",
            "Aggressive periosteal reaction (such as Codman triangle, onion-skinning, or 'sunburst' spiculated new bone).",
            "Cortical breakthrough with potential extension into adjacent soft tissues (typical of Osteosarcoma, Ewing's Sarcoma, or Chondrosarcoma).",
        ],
        "diagnostic_workup": [
            "Contrast-enhanced MRI of the entire affected bone (to assess intramedullary marrow skip lesions and neurovascular involvement).",
            "Chest CT and systemic staging workup before any biopsy procedure.",
            "Image-guided core needle biopsy planned directly by the multidisciplinary sarcoma team along the future surgical tract.",
        ],
        "oncology_orthopedic_guidance": [
            "URGENT referral to a dedicated Multidisciplinary Bone Sarcoma / Orthopedic Oncology Center.",
            "Avoid unplanned surgical curettage or open biopsy prior to sarcoma specialist evaluation to preserve limb-salvage options.",
        ],
    },
}


def get_recommendations(class_idx: int) -> dict:
    """Return structured educational clinical guidance for class 0 (Normal), 1 (Benign), or 2 (Malignant)."""
    if class_idx not in _RECOMMENDATIONS:
        raise ValueError(f"Bone tumor class index must be in 0..2, got {class_idx}")
    rec = dict(_RECOMMENDATIONS[class_idx])
    rec["disclaimer"] = MEDICAL_DISCLAIMER
    return rec
