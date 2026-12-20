# Model Artifacts

- `digitvision_metrics.json`: Actual evaluation metrics from the original Keras CNN training run reported in `VedantVijay_CNN_Streamlit_Report.pdf` (99.29% accuracy on 10,000 MNIST test images, 0.0217 test loss, 225,034 parameters).
- `digitvision_cnn.keras`: Generated locally or during Render setup by running:
  ```bash
  python -m backend.train --epochs 8
  ```
  It is ~2.7 MB (well within standard Git/Render limits).
- `preview_mnist_mlp.bin` & `preview_mnist_mlp_meta.json`: Lightweight pure-JS MNIST neural network (98.06% test accuracy across all 10,000 MNIST test images) used strictly by the Node.js preview server when Python/TensorFlow is not installed.
