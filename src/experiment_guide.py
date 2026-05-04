"""
Experiment code map for the camouflaged object segmentation study.

All training, evaluation, and model-building logic for this project lives in
Jupyter notebooks at the repository root (TensorFlow / Keras). This module does
not import TensorFlow; it only documents where to look.

Notebook families
-----------------
- ``att unet *.ipynb`` (note the space in the filename pattern on disk):
  ResNet-50 **Attention U-Net** ablations (optimizer, dropout, CLAHE on/off).

- ``att-unet++*.ipynb``:
  ResNet-50 **Attention U-Net++** ablations.

Core symbols (search inside the active notebook)
-------------------------------------------------
- **Dataset loader:** ``load_data(img_path, mask_path)``
- **CLAHE branch:** LAB conversion + ``cv2.createCLAHE`` inside ``load_data``
  (only in CLAHE-enabled notebooks; absent in ``*clahesiz*`` notebooks).
- **Attention gate:** ``attention_gate(x, g, inter_channel)``
- **ResNet-50 encoder:** ``ResNet50`` from ``tensorflow.keras.applications``
  inside the builder function (e.g. ``build_unet`` or
  ``build_resnet50_attention_unet_plus_plus``).
- **Decoder / U-Net++ topology:** layers following the encoder extraction in the
  same builder.
- **Loss / compile:** ``model.compile`` with ``binary_focal_crossentropy`` in
  the notebooks we inspected.
- **Metrics:** Keras ``IoU`` / ``MeanIoU`` plus custom ``dice_coefficient``,
  precision, recall, F1-style metrics defined as functions in code cells.
- **Training loop:** ``model.fit`` with ``validation_split`` and K-fold loops.
- **Evaluation:** ``model.evaluate`` and CSV export cells under
  ``Project_Outputs/`` (legacy) or your own ``outputs/`` paths.

For prose documentation, see the ``docs/`` directory and ``README.md``.
"""

NOTEBOOK_FAMILY_ATTENTION_UNET = "att unet *.ipynb"
NOTEBOOK_FAMILY_ATTENTION_UNET_PLUS_PLUS = "att-unet++*.ipynb"
