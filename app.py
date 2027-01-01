"""Advancement 3: a simple web demo - upload a leaf photo, get a diagnosis.

Shows the top-3 predicted diseases and a Grad-CAM heatmap so the user can see
which part of the photo the model used. Low-confidence predictions get a
warning, because field photos are exactly where these models are unreliable.

Usage (local or Colab):
  python app.py --run results/resnet50_strong_s0
  python app.py --run results/fewshot/resnet50_strong_s0_kall --share   # public link from Colab
"""
import argparse
import os
import sys

import gradio as gr
import numpy as np
import torch
from PIL import Image
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
from classmap import CLASSES  # noqa: E402
from common import DEVICE, build_model, get_transforms, gradcam_target, img_size, model_name_of  # noqa: E402

LOW_CONF = 0.5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="folder that contains model.pt")
    ap.add_argument("--share", action="store_true")
    args = ap.parse_args()

    name = model_name_of(args.run)
    model = build_model(name, pretrained=False).to(DEVICE).eval()
    model.load_state_dict(torch.load(os.path.join(args.run, "model.pt"), map_location=DEVICE))
    layers, reshape = gradcam_target(model, name)
    cam = GradCAM(model=model, target_layers=layers, reshape_transform=reshape)
    tf = get_transforms("eval", img_size(name))
    show_tf = tf.transforms[:2]

    def diagnose(img):
        if img is None:
            return None, None, ""
        img = Image.fromarray(img).convert("RGB")
        x = tf(img).unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            p = model(x).softmax(1)[0].cpu().numpy()
        top = p.argsort()[::-1][:3]
        disp = img
        for t in show_tf:
            disp = t(disp)
        rgb = np.asarray(disp, dtype=np.float32) / 255.0
        heat = show_cam_on_image(rgb, cam(input_tensor=x, targets=None)[0], use_rgb=True)
        note = ""
        if p[top[0]] < LOW_CONF:
            note = ("⚠️ Low confidence. The model is unsure - try a closer photo of a single leaf "
                    "in good light, or ask an agronomist.")
        return {CLASSES[i].replace("_", " "): float(p[i]) for i in top}, heat, note

    demo = gr.Interface(
        fn=diagnose,
        inputs=gr.Image(label="Leaf photo"),
        outputs=[gr.Label(num_top_classes=3, label="Diagnosis"),
                 gr.Image(label="Where the model looked (Grad-CAM)"),
                 gr.Markdown()],
        title="Plant Leaf Disease Detector — lab to field",
        description=(f"Model: {os.path.basename(os.path.normpath(args.run))}. Covers 27 classes across apple, "
                     "pepper, blueberry, cherry, corn, peach, potato, raspberry, soybean, squash, "
                     "strawberry, tomato and grape. Research demo — not a substitute for an expert."),
    )
    demo.launch(share=args.share)


if __name__ == "__main__":
    main()
