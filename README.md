# Handwritten Digit Recognizer

**Live demo: [rehmak.github.io/digit-recognizer](https://rehmak.github.io/digit-recognizer/)**

Draw a number from 0 to 9 and a neural network recognises it instantly, **running entirely in your browser** with no server and no ML library. The model is trained in Python with scikit-learn, exported to JSON, and then run by about 20 lines of plain JavaScript.

> Built in December 2026 with AI coding assistance (Claude) as a learning project. All results below come from actually running the code.

## Results

| Model | Test accuracy (450 unseen digits) | Accuracy when digits are shifted 1 pixel |
|---|---|---|
| Logistic regression (baseline) | 96.2% | 13.1% |
| **Neural network + data augmentation** | **98.7%** | **69.6%** |

The neural network is a little more accurate on clean digits, but the big win is **robustness**. Because it was trained on shifted copies of each image, it copes far better with off-centre handwriting, which is what real users actually draw.

![Confusion matrix](outputs/confusion_matrix.png)

## How it works

1. **Data.** The UCI *Optical Recognition of Handwritten Digits* dataset: 1,797 real handwritten digits, each an 8×8 grid of values from 0 to 16.
2. **Augmentation.** Every training image is also copied shifted up, down, left and right by one pixel, which gives 5× more training data.
3. **Model.** A multi-layer perceptron: 64 inputs → 128 hidden neurons (ReLU) → 10 outputs (softmax).
4. **Export.** `train.py` saves the learned weights and biases to `web/model.json`.
5. **In the browser.** `web/index.html` takes your drawing, crops it to the ink, fits it into a 32×32 box and counts the inked pixels in each 4×4 block, the same way the original dataset was made. That produces an 8×8 input, and the page runs the forward pass (matrix multiply → ReLU → matrix multiply → softmax) in JavaScript.

A check run confirms the JavaScript forward pass gives the same predictions as scikit-learn.

## Run it

```bash
pip install scikit-learn numpy matplotlib
python train.py                 # trains and writes web/model.json
cd web && python -m http.server # then open http://localhost:8000
```

## Known limitations

- 8×8 pixels is very low resolution, so a very thin "1" can be read with lower confidence.
- The dataset comes from a limited group of writers, so unusual handwriting styles may be misread.

## Ideas to extend it

- Train a small CNN on the larger MNIST dataset (28×28) and compare
- Let users correct wrong predictions and collect them as new training data

**Tools:** Python, scikit-learn, NumPy, Matplotlib, JavaScript, HTML Canvas
