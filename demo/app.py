"""Web demo: pick a test patient's MRI slice, or upload one, and see the tumor the trained U-Net finds, outlined in red.

From the repo folder:
    python demo/app.py
then open the address it prints (usually http://127.0.0.1:7860).
"""
import os
import sys
import urllib.request

import cv2
import gradio as gr
import numpy as np

# In the repo the project's code is one folder up; on Hugging Face it sits next to this file.
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from predict import load_slice, load_trained_model, predict_tumor  # noqa: E402
from train import MODEL_PATH  # noqa: E402

MODEL_URL = "https://github.com/OmPatel17/Brain-Tumor-Segmentation-using-ML/releases/latest/download/unet.keras"
RESULTS_URL = "https://github.com/OmPatel17/Brain-Tumor-Segmentation-using-ML#results"
GITHUB_URL = "https://github.com/OmPatel17"
LINKEDIN_URL = "https://www.linkedin.com/in/om-patel-28b4b4261"
EXAMPLES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "examples")
# Slices from test patients, which the model never saw during training, in the order shown.
TEST_PATIENTS = [
    ("TCGA_DU_6407_19860514_38.png", "No tumor"),
    ("TCGA_HT_7686_19950629_13.png", "Large tumor"),
    ("TCGA_DU_7306_19930512_22.png", "Dark scan"),
    ("TCGA_FG_6688_20020215_27.png", "Dark scan 2"),
]
FIRST_PATIENT = 1

# The slices' three channels are pre-contrast, FLAIR and post-contrast MRI. Shown in color they look green,
# so people see the FLAIR channel in gray, the sequence the tumor masks were drawn on.
FLAIR_CHANNEL = 1
# Drawn at 3x the model's 256x256 so a 3-pixel outline stays thin when the viewer is about 750 px wide.
DISPLAY_SIZE = 768
OUTLINE_COLOR = (255, 80, 70)
FILL_OPACITY = 0.25
UNREADABLE_FILE = "Couldn't read that file. Upload a PNG, JPG or TIF of one MRI slice."

LINK = 'target="_blank" rel="noopener"'  # New tab: GitHub and LinkedIn refuse to load inside a Hugging Face Space's frame.

HEADER = f"""
<div class="site-header">
  <a class="name" href="{LINKEDIN_URL}" {LINK}>Om Patel</a>
  <nav>
    <a href="{GITHUB_URL}" {LINK}>GitHub</a>
    <a href="{RESULTS_URL}" {LINK}>Full results</a>
    <a href="{LINKEDIN_URL}" {LINK}>LinkedIn</a>
  </nav>
</div>
"""

INTRO = """
<h1>I trained a U-Net to find brain tumors in MRI scans.</h1>
<p class="intro">Pick a test patient or upload your own slice. Anything the model thinks is tumor gets outlined in red.
Drag the slider to see the original scan underneath.</p>
"""

CODE_LINK = f'<a class="code-link" href="{GITHUB_URL}" {LINK}>Read the code on GitHub</a>'

TEST_PATIENTS_HEADING = '<h2>Test patients <span class="muted">(none of these were in training)</span></h2>'

MISSED_NOTE = '<p class="note">My first model missed both dark scans. This version finds them.</p>'

RESULTS = """
<h2>How it did on 11 patients it never saw</h2>
<table class="results">
  <thead><tr><th>Metric</th><th>Result</th></tr></thead>
  <tbody>
    <tr><td>Dice score</td><td>0.87</td></tr>
    <tr><td>Patients where it missed the tumor</td><td>0 of 11</td></tr>
    <tr><td>Patients used for training</td><td>79</td></tr>
  </tbody>
</table>
"""

FOOTER = """
<div class="site-footer">
  <span>Student research project. Not for medical use.</span>
  <span>Built with Gradio</span>
</div>
"""

FONT = ["-apple-system", "BlinkMacSystemFont", "Segoe UI", "Roboto", "Helvetica Neue", "Arial", "sans-serif"]

THEME = gr.themes.Base(
    primary_hue=gr.themes.colors.neutral,
    neutral_hue=gr.themes.colors.neutral,
    font=FONT,
    font_mono=["ui-monospace", "SFMono-Regular", "Menlo", "monospace"],
).set(
    body_background_fill="#FBFBFA",
    body_text_color="#111111",
    body_text_color_subdued="#555555",
    background_fill_primary="#FBFBFA",
    block_background_fill="transparent",
    block_border_width="0px",
    block_shadow="none",
    block_padding="0px",
    layout_gap="24px",
    loader_color="#111111",
    link_text_color="#111111",
    link_text_color_hover="#555555",
    link_text_color_visited="#111111",
    link_text_color_active="#111111",
)

CSS = """
body, gradio-app { background: #FBFBFA !important; }
.gradio-container { max-width: none !important; margin: 0 !important; padding: 0 !important; color: #111111; }
.gradio-container .main { max-width: none !important; }
.gradio-container .main, .gradio-container .wrap, .gradio-container .contain { padding: 0 !important; }
/* Page width and padding sit on this column, not on .gradio-container: Gradio rewrites selectors inside @media to
   start from .contain, so only elements inside it can change for phones. */
#page {
  box-sizing: border-box; max-width: 1456px; /* 1360px of content plus 48px on each side */
  margin: 0 auto !important; padding: 28px 48px 32px !important; gap: 40px !important;
}
footer:not(.site-footer) { display: none !important; }

a { color: #111111; text-decoration: underline; text-underline-offset: 2px; }
a:hover { color: #555555; }
.gradio-container a:focus-visible, .gradio-container button:focus-visible, .gradio-container input:focus-visible,
#upload:focus-visible, #patients .thumbnail-item:focus-visible {
  outline: 2px solid #111111 !important;
  outline-offset: 2px !important;
  box-shadow: none !important;
}
.muted { color: #555555; font-weight: 400; }

.site-header {
  display: flex; justify-content: space-between; align-items: baseline; flex-wrap: wrap; gap: 12px;
  padding-bottom: 16px; border-bottom: 1px solid #E2E2DF;
}
.site-header a { padding: 0 !important; }
.site-header .name { font-size: 16px; font-weight: 600; text-decoration: none; }
.site-header nav { display: flex; gap: 20px; font-size: 15px; }

#main { gap: 64px !important; align-items: flex-start !important; }
#intro { gap: 24px !important; }
h1 {
  font-size: 44px !important; line-height: 1.15 !important; font-weight: 700 !important;
  letter-spacing: -0.02em; margin: 0 0 24px !important; color: #111111 !important;
}
.intro { font-size: 18px; line-height: 1.6; color: #444444; max-width: 36em; margin: 0; }
h2 { font-size: 15px !important; font-weight: 600 !important; margin: 0 !important; color: #111111 !important; }

#actions { gap: 12px !important; align-items: center !important; flex-wrap: wrap !important; }
#actions > * { flex: 0 0 auto !important; min-width: 0 !important; width: auto !important; }
#upload {
  background: #111111 !important; color: #FFFFFF !important; border: 0 !important; box-shadow: none !important;
  border-radius: 4px !important; height: 44px; padding: 0 20px !important; font-size: 15px !important; font-weight: 600 !important;
}
#upload:hover { background: #444444 !important; }
.code-link { font-size: 15px; }

#patients-section { gap: 10px !important; margin-top: 12px; }
#patients, #patients .grid-wrap {
  height: auto !important; min-height: 0 !important; max-height: none !important;
  padding: 0 !important; overflow: visible !important; border-radius: 0 !important;
}
#patients .grid-container { grid-template-columns: repeat(4, minmax(0, 1fr)) !important; gap: 10px !important; }
/* Gradio draws the caption on top of the thumbnail; the border moves to the image so the caption can sit below it. */
#patients .thumbnail-item {
  aspect-ratio: auto !important; height: auto !important; overflow: visible !important; filter: none !important;
  border: 0 !important; border-radius: 0 !important; background: none !important; box-shadow: none !important;
}
#patients .thumbnail-item img {
  box-sizing: border-box; width: 100% !important; height: auto !important; aspect-ratio: 1 / 1; object-fit: cover;
  border: 1px solid #D4D4D0; border-radius: 2px; background: #000000;
}
#patients .thumbnail-item.selected img { border: 2px solid #111111; }
#patients .caption-label {
  position: static !important; background: none !important; border: 0 !important; padding: 6px 0 0 !important;
  font-size: 14px !important; color: #111111 !important; opacity: 1 !important; text-align: left; white-space: normal !important;
}
#patients .thumbnail-item.selected .caption-label { font-weight: 600; }
.note { font-size: 14px; color: #555555; margin: 0; }

#results { margin-top: 8px; }
#results h2 { margin-bottom: 8px !important; }
.results { width: 100%; border-collapse: collapse; border: 0 !important; font-size: 15px; font-variant-numeric: tabular-nums; }
.results tr { border: 0 !important; }
.results th, .results td {
  padding: 9px 0 !important; text-align: left; background: none !important;
  border: 0 !important; border-bottom: 1px solid #E2E2DF !important;
}
.results th { font-weight: 600; border-bottom-color: #111111 !important; }
.results td { font-weight: 400; }
.results tr:last-child td { border-bottom: 0 !important; }
.results th:last-child, .results td:last-child { text-align: right; }

#viewer { gap: 12px !important; }
#comparison {
  height: auto !important; border: 1px solid #D4D4D0 !important; border-radius: 0 !important; background: #000000 !important;
}
#comparison .icon-button-wrapper, #comparison .icon-wrap { display: none !important; }
#comparison img { width: 100% !important; max-height: none !important; aspect-ratio: 1 / 1; object-fit: contain !important; }
#comparison img.small { height: auto !important; }
#comparison img.fixed { height: 100% !important; }
/* The divider is dragged by an invisible strip around the line, widened to 44px for fingers. */
#comparison .outer { width: 44px !important; left: -22px !important; }
#comparison .inner { width: 2px !important; left: 21px !important; background: #FFFFFF !important; }
.caption { font-size: 15px; margin: 0; }

.site-footer {
  display: flex; justify-content: space-between; flex-wrap: wrap; gap: 8px;
  padding-top: 16px; border-top: 1px solid #E2E2DF; font-size: 14px; color: #555555;
}

@media (max-width: 640px) {
  #page { padding: 28px 16px 32px !important; }
  h1 { font-size: 32px !important; }
}
"""

# Light no matter the visitor's system setting, so the page looks the same for everyone.
FORCE_LIGHT = "() => { document.body.classList.remove('dark'); }"


def main():
    model = load_trained_model(find_model())
    slices = [load_slice(os.path.join(EXAMPLES_DIR, name)) for name, _ in TEST_PATIENTS]
    first_view, first_position, first_caption = show_prediction(model, slices[FIRST_PATIENT])

    def update_viewer(image):
        view, position, caption = show_prediction(model, image)
        return gr.ImageSlider(view, slider_position=position), caption

    def handle_select(event: gr.SelectData):
        return update_viewer(slices[event.index])

    def handle_upload(path):
        try:
            image = load_slice(path)
        except FileNotFoundError:
            return gr.skip(), f'<p class="caption">{UNREADABLE_FILE}</p>', gr.skip()
        return *update_viewer(image), gr.Gallery(selected_index=None)

    with gr.Blocks(title="Brain tumor segmentation | Om Patel") as demo:
        with gr.Column(elem_id="page"):
            gr.HTML(HEADER)
            with gr.Row(elem_id="main"):
                with gr.Column(scale=43, min_width=420, elem_id="intro"):
                    gr.HTML(INTRO)
                    with gr.Row(elem_id="actions"):
                        upload = gr.UploadButton(
                            "Upload a slice",
                            file_types=[".png", ".jpg", ".jpeg", ".tif", ".tiff"],
                            type="filepath",
                            elem_id="upload",
                        )
                        gr.HTML(CODE_LINK)
                    with gr.Column(elem_id="patients-section"):
                        gr.HTML(TEST_PATIENTS_HEADING)
                        gallery = gr.Gallery(
                            [(to_display_gray(image), label) for image, (_, label) in zip(slices, TEST_PATIENTS)],
                            columns=4,
                            allow_preview=False,
                            selected_index=FIRST_PATIENT,
                            object_fit="cover",
                            height="auto",
                            show_label=False,
                            container=False,
                            buttons=[],
                            interactive=False,
                            elem_id="patients",
                        )
                        gr.HTML(MISSED_NOTE)
                    gr.HTML(RESULTS, elem_id="results")
                with gr.Column(scale=57, min_width=560, elem_id="viewer"):
                    viewer = gr.ImageSlider(
                        first_view,
                        type="numpy",
                        show_label=False,
                        container=False,
                        buttons=[],
                        interactive=False,
                        slider_position=first_position,
                        elem_id="comparison",
                    )
                    caption = gr.HTML(first_caption)
            gr.HTML(FOOTER)

        gallery.select(handle_select, outputs=[viewer, caption])
        upload.upload(handle_upload, inputs=upload, outputs=[viewer, caption, gallery])

    demo.launch(theme=THEME, css=CSS, js=FORCE_LIGHT, footer_links=[])


def find_model():
    """Returns the path of unet.keras, downloading it from the GitHub Release the first time if it isn't there."""
    if not os.path.exists(MODEL_PATH):
        print(f"Downloading the trained model (about 370 MB) from {MODEL_URL}")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    return MODEL_PATH


def show_prediction(model, image):
    """Runs the model on one slice; returns the viewer's (plain, outlined) pair, where its divider starts, and the caption."""
    tumor = predict_tumor(model, image)
    plain = cv2.resize(to_display_gray(image), (DISPLAY_SIZE, DISPLAY_SIZE), interpolation=cv2.INTER_CUBIC)
    # Outlined on the right of the divider: the "Large tumor" shown on load sits right of center, so at 50%
    # an outline on the left would be almost hidden.
    return (plain, draw_tumor(plain, tumor)), divider_position(tumor), describe_tumor(tumor)


def to_display_gray(image):
    """Returns the slice's FLAIR channel as a contrast-stretched gray RGB image. For display only: the model gets the original."""
    flair = image[..., FLAIR_CHANNEL].astype(np.float32)
    brightest = max(np.percentile(flair, 99.7), 1)
    gray = np.clip(flair / brightest, 0, 1) ** 0.85 * 255
    return np.repeat(gray.astype(np.uint8)[..., np.newaxis], 3, axis=-1)


def draw_tumor(plain, tumor):
    """Returns a copy of plain with the predicted tumor filled in translucent red and outlined."""
    # Enlarging the mask smoothly and then thresholding it keeps the outline from looking blocky at 3x.
    mask = cv2.resize(tumor.astype(np.float32), plain.shape[1::-1], interpolation=cv2.INTER_LINEAR) > 0.5
    outlined = plain.copy()
    outlined[mask] = (outlined[mask] * (1 - FILL_OPACITY) + np.array(OUTLINE_COLOR) * FILL_OPACITY).astype(np.uint8)
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    return cv2.drawContours(outlined, contours, -1, OUTLINE_COLOR, thickness=3, lineType=cv2.LINE_AA)


def divider_position(tumor):
    """Returns where the divider starts, in percent: 50, unless the whole tumor is left of center, where the outline
    (drawn right of the divider) would be hidden; then just left of the tumor."""
    columns = np.flatnonzero(tumor.any(axis=0))
    width = tumor.shape[1]
    if columns.size == 0 or columns.max() > width * 0.6:
        return 50
    return max(10, round(100 * columns.min() / width) - 5)


def describe_tumor(tumor):
    area = int(tumor.sum())
    if area == 0:
        return '<p class="caption">No tumor found in this slice.</p>'
    share = f"{area / tumor.size:.1%}"
    return f'<p class="caption">Predicted tumor: <b>{area:,} px</b> <span class="muted">({share} of the slice)</span></p>'


main()
