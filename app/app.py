"""Gradio web application: Trustworthy Plant Disease Detection."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Tuple

import gradio as gr
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    from app.inference import TrustworthyPlantPredictor
    from app.visualization import build_side_by_side_visuals
except ModuleNotFoundError:
    from inference import TrustworthyPlantPredictor
    from visualization import build_side_by_side_visuals
from src.utils.helpers import load_project_configs


def create_demo() -> Tuple[gr.Blocks, str, int, str]:
    cfg = load_project_configs()
    app_cfg = cfg["app"]
    predictor = TrustworthyPlantPredictor(root_dir=PROJECT_ROOT)
    available = predictor.discover_available_models()
    model_choices = [m["label"] for m in available] if available else ["No trained model found"]
    default_choice = model_choices[0]

    css_path = Path(__file__).resolve().parent / "styles.css"
    css_text = css_path.read_text(encoding="utf-8") if css_path.exists() else ""

    def _run_diagnosis(
        input_image: Image.Image | None,
        model_label: str,
        conf_threshold: float,
        mc_passes: int,
    ):
        if input_image is None:
            raise gr.Error("Please upload a leaf image (JPG, JPEG, or PNG) before running diagnosis.")

        res = predictor.predict(
            image=input_image,
            model_label=model_label,
            confidence_threshold=conf_threshold,
            mc_passes=mc_passes,
        )
        hm_pil, overlay_pil, side_by_side_pil = build_side_by_side_visuals(
            res["rgb_224"], res["heatmap"]
        )

        dec = res["decision"]
        accepted = dec["accepted"]
        conf_pct = res["confidence"] * 100.0
        leaf_pct = res["leaf_focus"]["inside_leaf_ratio"] * 100.0
        top20_pct = res["leaf_focus"]["top20_inside_leaf_ratio"] * 100.0

        if accepted:
            status_html = (
                f"<div class='status-accepted'>"
                f"ACCEPTED PREDICTION: {res['pred_class']} &nbsp;|&nbsp; "
                f"Calibrated Confidence: {conf_pct:.1f}% (Threshold: {conf_threshold*100:.0f}%)"
                f"</div>"
            )
            display_pred = res["pred_class"]
        else:
            status_html = (
                f"<div class='status-rejected'>"
                f"REJECTED: {dec['message']} &nbsp;|&nbsp; "
                f"Top Candidate ({res['pred_class']}) Confidence: {conf_pct:.1f}% &lt; {conf_threshold*100:.0f}%"
                f"</div>"
            )
            display_pred = f"Uncertain (Candidate: {res['pred_class']})"

        explanation_md = (
            f"### Prediction & Reliability Summary\n"
            f"- **Model**: `{res['model_label']}` (Temperature $T = {res['temperature']:.3f}$)\n"
            f"- **Predicted Class**: **{display_pred}**\n"
            f"- **Calibrated Confidence**: **{conf_pct:.2f}%** *(note: softmax confidence is a model estimate, not a formal correctness guarantee)*\n"
            f"- **MC-Dropout Uncertainty ({mc_passes} passes)**: Predictive Entropy = `{res['entropy']:.4f}`, Std = `{res['pred_std']:.4f}`\n"
            f"- **Visual Explanation ({res['expl_method']})**: Approximately **{leaf_pct:.1f}%** of total activation mass "
            f"(and **{top20_pct:.1f}%** of peak top-20% activation) falls within the segmented leaf region. "
            f"Saliency maps indicate visual regions influencing model activation rather than causal proof."
        )

        return (
            input_image.convert("RGB"),
            display_pred,
            f"{conf_pct:.2f}% (Entropy: {res['entropy']:.3f})",
            status_html,
            res["top5"],
            hm_pil,
            side_by_side_pil,
            explanation_md,
        )

    with gr.Blocks(title=app_cfg["title"]) as demo:
        gr.HTML(
            "<div class='hero-banner'>"
            "<h1>Trustworthy Plant Disease Detection</h1>"
            "<p>Calibrated Confidence, Uncertainty Rejection, and Visual Explainability Under Lab-to-Field Distribution Shift</p>"
            "</div>"
        )

        with gr.Row():
            with gr.Column(scale=1):
                input_img = gr.Image(type="pil", label="Upload Plant Leaf Image (JPG / JPEG / PNG)", sources=["upload"])
                model_dd = gr.Dropdown(choices=model_choices, value=default_choice, label="Select Trained Model")
                thr_slider = gr.Slider(
                    minimum=0.30,
                    maximum=0.95,
                    value=float(app_cfg["confidence_threshold"]),
                    step=0.05,
                    label="Confidence Rejection Threshold",
                )
                mc_slider = gr.Slider(
                    minimum=5,
                    maximum=30,
                    value=int(app_cfg["mc_passes"]),
                    step=1,
                    label="MC-Dropout Stochastic Passes",
                )
                run_btn = gr.Button("Analyze Leaf Image", variant="primary")

            with gr.Column(scale=2):
                status_banner = gr.HTML(label="Uncertainty Status")
                with gr.Row():
                    pred_box = gr.Textbox(label="Predicted Disease Class", interactive=False)
                    conf_box = gr.Textbox(label="Calibrated Confidence & Entropy", interactive=False)
                with gr.Row():
                    uploaded_view = gr.Image(type="pil", label="Uploaded Image")
                    heatmap_view = gr.Image(type="pil", label="Grad-CAM / Attention Heatmap")
                side_by_side_view = gr.Image(
                    type="pil",
                    label="Side-by-Side Explanation (Original | Heatmap | Overlay)",
                )
                top5_probs = gr.Label(num_top_classes=5, label="Top-5 Calibrated Class Probabilities")
                explanation_box = gr.Markdown()

        gr.HTML(
            "<div class='disclaimer-box'>"
            "<strong>Research Prototype Disclaimer:</strong> This application is an academic deep learning research prototype "
            "designed to study lab-to-field domain shift (PlantVillage to PlantDoc), confidence calibration, and visual explainability. "
            "It is <strong>not</strong> a substitute for professional agronomic or plant pathological diagnosis."
            "</div>"
        )

        run_btn.click(
            fn=_run_diagnosis,
            inputs=[input_img, model_dd, thr_slider, mc_slider],
            outputs=[
                uploaded_view,
                pred_box,
                conf_box,
                status_banner,
                top5_probs,
                heatmap_view,
                side_by_side_view,
                explanation_box,
            ],
        )

    return demo, str(app_cfg["server_name"]), int(app_cfg["server_port"]), css_text


if __name__ == "__main__":
    demo_app, host, port, custom_css = create_demo()
    demo_app.launch(server_name=host, server_port=port, share=False, css=custom_css)
