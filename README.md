# Handwritten Math Expression Solver

A deep learning and computer vision project that detects, recognizes, and evaluates handwritten mathematical expressions from images using a pre-trained Convolutional Neural Network (CNN) and OpenCV.

## Features

- **Automatic Character Segmentation:** Extracts individual handwritten digits and operators from notebook or plain paper photos while suppressing background shadows and ruled lines.
- **Robust Preprocessing:** Normalizes stroke thickness using distance transforms and morphological background illumination normalization.
- **Multi-Scale Ensemble Inference:** Evaluates each character across multiple scales and stroke weights for higher accuracy and confidence.
- **Safe Expression Evaluation:** Parses and computes recognized expressions using Python's `ast` module (following standard BODMAS/PEMDAS precedence) with support for brackets (`[` and `]`) and implicit multiplication.
- **Visual Output Generation:** Saves an annotated image (`project_output.png`) showing bounding boxes, per-character confidence scores, and the final calculated result.

## Supported Symbols (16 Classes)

- **Digits:** `0`, `1`, `2`, `3`, `4`, `5`, `6`, `7`, `8`, `9`
- **Operators:** `+`, `-`, `*`, `%` (modulo or division)
- **Brackets:** `[`, `]`

## Sample Outputs

> **Note:** Upload your generated output images into an `assets/` folder in your repository and update the filenames below if needed.


### Example: Multiplication (`5 * 3 = 15`)
![Multiplication Output](project_output.png)

## Project Structure

```text
├── math_solver_model.h5   # Pre-trained CNN model (28x28 grayscale input)
├── main.py                # Main script for segmentation, prediction, and calculation
├── requirements.txt       # Python dependencies
├── README.md              # Project documentation
└── assets/                # Sample input and output images
```

## Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/your-username/your-repo-name.git
   cd your-repo-name
   ```

2. **Install the required packages:**
   ```bash
   pip install -r requirements.txt
   ```

## Usage

1. Place your pre-trained `math_solver_model.h5` file in the root directory.
2. Update the image path in `main.py`:
   ```python
   read_and_calculate(
       "assets/sample_input.png",
       rotate_deg=0,
       percent_as_division=False,
       show_output=True,
       auto_download=False,
   )
   ```
3. Run the script:
   ```bash
   python main.py
   ```

The annotated result will be saved as `project_output.png`.

## Technologies Used

- **Python 3**
- **TensorFlow / Keras** — CNN inference
- **OpenCV** — Image preprocessing and character segmentation
- **NumPy** — Array and numerical operations
- **Matplotlib** — Visualization and saving annotated outputs
