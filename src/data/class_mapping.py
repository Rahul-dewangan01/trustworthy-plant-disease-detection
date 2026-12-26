"""Explicit, verified class alignment between PlantVillage (38) and PlantDoc (27/28)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

from src.utils.helpers import save_json

# Each entry: canonical_name -> (plantvillage_folder_name, plantdoc_folder_name)
# Only genuinely matching botanical crop + disease pairs are included.
VERIFIED_CLASS_PAIRS: Dict[str, Tuple[str, str]] = {
    "Apple___Apple_scab": ("Apple___Apple_scab", "Apple_Scab_Leaf"),
    "Apple___Cedar_apple_rust": ("Apple___Cedar_apple_rust", "Apple_rust_leaf"),
    "Apple___healthy": ("Apple___healthy", "Apple_leaf"),
    "Bell_pepper___Bacterial_spot": ("Pepper,_bell___Bacterial_spot", "Bell_pepper_leaf_spot"),
    "Bell_pepper___healthy": ("Pepper,_bell___healthy", "Bell_pepper_leaf"),
    "Blueberry___healthy": ("Blueberry___healthy", "Blueberry_leaf"),
    "Cherry___healthy": ("Cherry_(including_sour)___healthy", "Cherry_leaf"),
    "Corn___Gray_leaf_spot": ("Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot", "Corn_Gray_leaf_spot"),
    "Corn___Northern_Leaf_Blight": ("Corn_(maize)___Northern_Leaf_Blight", "Corn_leaf_blight"),
    "Corn___Common_rust": ("Corn_(maize)___Common_rust_", "Corn_rust_leaf"),
    "Grape___Black_rot": ("Grape___Black_rot", "grape_leaf_black_rot"),
    "Grape___healthy": ("Grape___healthy", "grape_leaf"),
    "Peach___healthy": ("Peach___healthy", "Peach_leaf"),
    "Potato___Early_blight": ("Potato___Early_blight", "Potato_leaf_early_blight"),
    "Potato___Late_blight": ("Potato___Late_blight", "Potato_leaf_late_blight"),
    "Raspberry___healthy": ("Raspberry___healthy", "Raspberry_leaf"),
    "Soybean___healthy": ("Soybean___healthy", "Soyabean_leaf"),
    "Squash___Powdery_mildew": ("Squash___Powdery_mildew", "Squash_Powdery_mildew_leaf"),
    "Strawberry___healthy": ("Strawberry___healthy", "Strawberry_leaf"),
    "Tomato___Bacterial_spot": ("Tomato___Bacterial_spot", "Tomato_leaf_bacterial_spot"),
    "Tomato___Early_blight": ("Tomato___Early_blight", "Tomato_Early_blight_leaf"),
    "Tomato___Late_blight": ("Tomato___Late_blight", "Tomato_leaf_late_blight"),
    "Tomato___Leaf_Mold": ("Tomato___Leaf_Mold", "Tomato_mold_leaf"),
    "Tomato___Septoria_leaf_spot": ("Tomato___Septoria_leaf_spot", "Tomato_Septoria_leaf_spot"),
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": ("Tomato___Tomato_Yellow_Leaf_Curl_Virus", "Tomato_leaf_yellow_virus"),
    "Tomato___Tomato_mosaic_virus": ("Tomato___Tomato_mosaic_virus", "Tomato_leaf_mosaic_virus"),
    "Tomato___healthy": ("Tomato___healthy", "Tomato_leaf"),
}

EXCLUDED_PLANTVILLAGE_CLASSES: Dict[str, str] = {
    "Apple___Black_rot": "No corresponding class in PlantDoc.",
    "Cherry_(including_sour)___Powdery_mildew": "No corresponding class in PlantDoc.",
    "Corn_(maize)___healthy": "No healthy corn leaf class in PlantDoc.",
    "Grape___Esca_(Black_Measles)": "No corresponding class in PlantDoc.",
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)": "No corresponding class in PlantDoc.",
    "Orange___Haunglongbing_(Citrus_greening)": "No citrus/orange class in PlantDoc.",
    "Peach___Bacterial_spot": "No corresponding class in PlantDoc.",
    "Potato___healthy": "No healthy potato leaf class in PlantDoc.",
    "Strawberry___Leaf_scorch": "No corresponding class in PlantDoc.",
    "Tomato___Spider_mites Two-spotted_spider_mite": "PlantDoc has only 2 images (0 in test), insufficient for stratified calibration & OOD evaluation.",
    "Tomato___Target_Spot": "No corresponding class in PlantDoc.",
}

EXCLUDED_PLANTDOC_CLASSES: Dict[str, str] = {
    "Tomato_two_spotted_spider_mites_leaf": "Only 2 samples in train and 0 in test; insufficient for calibration/test split.",
}


def _norm_key(name: str) -> str:
    return name.strip().lower().replace(" ", "_")


def build_class_mapping(
    available_pv_classes: Iterable[str],
    available_pd_classes: Iterable[str],
    output_json: str | Path,
    report_md: str | Path | None = None,
) -> Dict[str, Any]:
    """Create and verify an identical class-to-index mapping across PlantVillage and PlantDoc."""
    pv_lookup = {_norm_key(c): c for c in available_pv_classes}
    pd_lookup = {_norm_key(c): c for c in available_pd_classes}

    classes: List[str] = []
    pv_to_canonical: Dict[str, str] = {}
    pd_to_canonical: Dict[str, str] = {}
    skipped_pairs: Dict[str, str] = {}

    for canonical, (pv_expected, pd_expected) in sorted(VERIFIED_CLASS_PAIRS.items()):
        pv_actual = pv_lookup.get(_norm_key(pv_expected))
        pd_actual = pd_lookup.get(_norm_key(pd_expected))
        if pv_actual and pd_actual:
            classes.append(canonical)
            pv_to_canonical[pv_actual] = canonical
            pd_to_canonical[pd_actual] = canonical
        else:
            skipped_pairs[canonical] = f"pv_found={bool(pv_actual)}, pd_found={bool(pd_actual)}"

    class_to_idx = {c: idx for idx, c in enumerate(classes)}
    idx_to_class = {str(idx): c for idx, c in enumerate(classes)}

    unmapped_pv = {
        c: EXCLUDED_PLANTVILLAGE_CLASSES.get(c, "Unmapped PlantVillage class")
        for c in sorted(available_pv_classes)
        if c not in pv_to_canonical
    }
    unmapped_pd = {
        c: EXCLUDED_PLANTDOC_CLASSES.get(c, "Unmapped PlantDoc class")
        for c in sorted(available_pd_classes)
        if c not in pd_to_canonical
    }

    payload: Dict[str, Any] = {
        "num_classes": len(classes),
        "classes": classes,
        "class_to_idx": class_to_idx,
        "idx_to_class": idx_to_class,
        "plantvillage_to_canonical": pv_to_canonical,
        "plantdoc_to_canonical": pd_to_canonical,
        "excluded_plantvillage": unmapped_pv,
        "excluded_plantdoc": unmapped_pd,
        "skipped_verified_pairs": skipped_pairs,
    }
    save_json(payload, output_json)

    if report_md is not None:
        md_lines = [
            "# Class Mapping Verification Report",
            "",
            f"- **Verified Common Classes**: {len(classes)}",
            f"- **Excluded PlantVillage Classes**: {len(unmapped_pv)}",
            f"- **Excluded PlantDoc Classes**: {len(unmapped_pd)}",
            "",
            "## Mapped Classes (Identical Index Across Domains)",
            "",
            "| Index | Canonical Class | PlantVillage Folder | PlantDoc Folder |",
            "|---:|---|---|---|",
        ]
        inv_pv = {v: k for k, v in pv_to_canonical.items()}
        inv_pd = {v: k for k, v in pd_to_canonical.items()}
        for idx, c in enumerate(classes):
            md_lines.append(f"| {idx} | `{c}` | `{inv_pv[c]}` | `{inv_pd[c]}` |")

        md_lines.extend(["", "## Excluded Classes", ""])
        for k, reason in unmapped_pv.items():
            md_lines.append(f"- **PlantVillage** `{k}`: {reason}")
        for k, reason in unmapped_pd.items():
            md_lines.append(f"- **PlantDoc** `{k}`: {reason}")

        rep_path = Path(report_md)
        rep_path.parent.mkdir(parents=True, exist_ok=True)
        rep_path.write_text("\n".join(md_lines), encoding="utf-8")

    return payload
