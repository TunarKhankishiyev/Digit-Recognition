# Intelligent Handwritten Digit Recognition

**Artificial Intelligence, Team Project (Topic 7)**

Authors: Aliyev Huseyn and Xankisiyev Tunar

## 1. Introduction

In this project we built a system that reads a handwritten digit (0 to 9) from a small image and tells the user which digit it is. Many people still type numbers from paper by hand: post offices copy postal codes, teachers enter exam scores, and office staff fill in forms. Doing this manually is slow and tiring, and it leads to typing mistakes.

Our goal was to reduce this manual work. We also wanted the system to be honest about its limits, so we designed it to send unsure cases to a person instead of guessing.

|  |  |
| --- | --- |
| **Problem** | Read a handwritten digit (0-9) from a small image automatically. |
| **Intended users** | Post offices, teachers, and office staff who type numbers from paper. |
| **Benefit** | Less manual typing; unsure cases are checked by a person. |

## 2. Objectives

We set the following objectives for the project:

- Prepare a standard handwritten digit dataset and split it correctly into training, validation and test parts.
- Build a simple baseline model and compare it with stronger neural networks.
- Tune the model and make it robust to small changes in how a digit is written or placed.
- Evaluate the final model carefully, including its most common mistakes.
- Add a confidence rule so that low-confidence predictions are passed to a person.
- Provide a way for users to draw their own digit, test the model, and send feedback.

## 3. Tools and Environment

We wrote the project in Python inside a Jupyter notebook. We used TensorFlow 2.21.0 with Keras 3.15.1 for the neural networks, scikit-learn for the baseline model and the metrics, NumPy and pandas for data handling, Matplotlib for the figures, and SciPy and Pillow for image processing. We fixed the random seed to 42 so that our results can be repeated. We trained everything on a CPU on Windows, because TensorFlow does not use the GPU on native Windows, which explains the training times we report below.

## 4. Data

We used the MNIST dataset, which contains grayscale images of handwritten digits, each of size 28 by 28 pixels. It has 60,000 training images and 10,000 test images. We looked at sample images of every digit and at the number of training images per digit, and we saw that the ten classes are reasonably balanced.

We prepared the data in three steps:

1. We scaled all pixel values from the range 0-255 to the range 0-1.
2. We took 6,000 images out of the training set to form a validation set, using stratified sampling so that every digit keeps the same share. This left 54,000 images for training.
3. We added a channel dimension so that the images can be used by convolutional networks, giving the shapes (54000, 28, 28, 1) for training, (6000, 28, 28, 1) for validation and (10000, 28, 28, 1) for testing.

We used the validation set to choose the best model and kept the test set untouched until the final evaluation, so that the test results are fair.

## 5. Methodology

### 5.1 Baseline: logistic regression

We started with logistic regression on the flattened pixels. It is simple, has only 7,850 parameters, and gives us a reference point. Without a baseline we would not know how much the neural networks actually improve the result. We limited it to 100 iterations, and the solver reported that it did not fully converge, so this baseline could probably be improved slightly with more iterations. Even so, it shows what a simple linear model can reach.

### 5.2 Model A: Multi-Layer Perceptron (MLP)

The MLP flattens the image and passes it through two hidden layers with 128 and 64 neurons (ReLU activation), followed by a 10-neuron softmax output layer. It has 109,386 parameters. This model treats the image as a flat list of pixels and does not use the 2D structure of the image.

### 5.3 Model B: Convolutional Neural Network (CNN)

The CNN uses two convolution layers (32 and 64 filters, 3 by 3) with max pooling after each, then a dense layer with 64 neurons and a softmax output. It has 121,930 parameters. Convolution layers look for local shapes such as edges and curves, which is a good match for handwriting.

### 5.4 Model C: CNN with augmentation and dropout

Our final architecture is a deeper CNN with 197,482 parameters. It has the following parts:

- Data augmentation layers that randomly rotate (small angle), shift (up to 10%) and zoom (up to 10%) the training images. These layers are active only during training.
- Four convolution layers (two with 32 filters, two with 64 filters), each pair followed by max pooling.
- A dense layer with 128 neurons and a dropout rate of 0.4 to reduce overfitting.
- A softmax output layer with 10 classes.

The idea is that augmentation teaches the network that a digit is still the same digit when it is slightly moved, tilted or resized, as happens with real handwriting.

### 5.5 Training setup

We trained all neural networks with the Adam optimizer (learning rate 0.001), the sparse categorical cross-entropy loss, and a batch size of 128. We used early stopping with a patience of 3 epochs and restored the best weights, so training stops when the validation loss no longer improves. Because of this, the MLP stopped after 10 epochs, the CNN after 7 epochs, and the augmented CNN after 18 epochs. The learning curves (training loss compared with validation loss) are saved as `results/learning_curves.png`.

### 5.6 Hyperparameter tuning

We tested three learning rates on the CNN, training each for 3 epochs and comparing validation accuracy:

| Learning rate | Validation accuracy |
| --- | --- |
| 0.01 | 98.08% |
| 0.001 | 98.43% |
| 0.0001 | 96.10% |

A rate of 0.001 gave the best result. The rate of 0.01 was slightly worse, and 0.0001 learned too slowly in the short training time. We therefore used 0.001 for all models.

## 6. Results

### 6.1 Model comparison

We compared all models on the validation set and on the untouched test set:

| Model | Val. accuracy | Test accuracy | Test macro F1 | Test errors (of 10,000) | Parameters | Train time (s) |
| --- | --- | --- | --- | --- | --- | --- |
| Baseline (logistic regression) | 92.23% | 92.45% | 0.9234 | 755 | 7,850 | 163.8 |
| A: MLP | 97.35% | 97.54% | 0.9752 | 246 | 109,386 | 10.4 |
| B: CNN | 98.67% | 98.76% | 0.9875 | 124 | 121,930 | 24.7 |
| C: CNN + augmentation + dropout | 99.42% | 99.42% | 0.9942 | 58 | 197,482 | 167.0 |

Each step brought a clear improvement. Moving from the baseline to the MLP cut the errors from 755 to 246. Using convolutions (Model B) reduced them to 124, and adding augmentation and dropout (Model C) reduced them to 58. We selected Model C as the best model because it had the highest validation accuracy, and we saved it as `models/best_model.keras`. Compared with the baseline, it makes about 13 times fewer mistakes.

Model C also took the longest to train (167 seconds), but this cost is paid only once, and prediction for a single image is fast.

### 6.2 Per-class performance

The classification report for Model C shows that every digit is recognised with an F1-score of at least 0.99:

| Digit | Precision | Recall | F1-score |
| --- | --- | --- | --- |
| 0 | 0.9969 | 0.9969 | 0.9969 |
| 1 | 0.9965 | 0.9965 | 0.9965 |
| 2 | 0.9980 | 0.9893 | 0.9937 |
| 3 | 0.9941 | 0.9941 | 0.9941 |
| 4 | 0.9959 | 0.9949 | 0.9954 |
| 5 | 0.9867 | 0.9944 | 0.9905 |
| 6 | 0.9958 | 0.9906 | 0.9932 |
| 7 | 0.9875 | 0.9971 | 0.9923 |
| 8 | 0.9979 | 0.9949 | 0.9964 |
| 9 | 0.9921 | 0.9931 | 0.9926 |

The weakest class is digit 5 (F1 = 0.9905), but the difference between classes is very small, so the model is not strongly biased towards any digit.

### 6.3 Error analysis

We drew a confusion matrix and a second version with the correct predictions removed, so that the mistakes are easy to see. The most frequent confusions are:

| True digit | Predicted digit | Count |
| --- | --- | --- |
| 2 | 7 | 10 |
| 4 | 9 | 5 |
| 3 | 5 | 4 |
| 9 | 5 | 3 |
| 9 | 4 | 3 |

These pairs look similar when written quickly (for example a 2 with a straight top and a 7, or a 4 with a closed top and a 9), so they are understandable mistakes. We also displayed the 16 mistakes where the model was most confident, to understand what kind of images it fails on. Many of these images are unclear even for a human reader.

### 6.4 Confidence and human checking

The model outputs a probability for each digit, and we use the highest one as its confidence. We tested what happens if the system answers automatically only when confidence is above a threshold:

| Confidence threshold | Answered automatically | Accuracy on answered cases |
| --- | --- | --- |
| 0.00 | 100.00% | 99.42% |
| 0.50 | 99.92% | 99.47% |
| 0.80 | 99.42% | 99.74% |
| 0.90 | 99.08% | 99.85% |
| 0.99 | 97.47% | 99.96% |

This table shows a useful trade-off. With a threshold of 0.8, the system still answers 99.42% of the images by itself, and its accuracy on those answers rises to 99.74%. With a threshold of 0.99, only about 2.5% of the images go to a person, and the automatic answers are correct 99.96% of the time. In our demo application we use 0.8: below this value the system shows “Not sure” and asks the user to check the result. Each organisation can choose its own threshold depending on how costly a mistake is.

### 6.5 Robustness to shifted digits

In real use, digits are not always in the centre of the image. To test this, we shifted the test images to the right by 0 to 5 pixels and measured the accuracy of the three neural networks:

| Shift (pixels) | A: MLP | B: CNN | C: CNN + aug. + dropout |
| --- | --- | --- | --- |
| 0 | 97.54% | 98.76% | 99.42% |
| 1 | 95.41% | 98.28% | 99.49% |
| 2 | 82.06% | 96.30% | 99.43% |
| 3 | 56.28% | 86.60% | 99.19% |
| 4 | 34.49% | 66.45% | 98.94% |
| 5 | 21.97% | 42.43% | 97.84% |

The MLP and the plain CNN lose accuracy quickly when the digit moves, while Model C stays above 97.8% even with a 5-pixel shift. This confirms that the augmentation was worth the extra training time, and it is the main reason we chose Model C.

## 7. Interactive Application: Draw Your Own Digit

To make the project usable, we added a part where a person draws a digit and the model predicts it. Because a hand-drawn picture looks different from an MNIST image, we wrote a preprocessing function that:

1. Converts the drawing to grayscale and turns it into white ink on a black background.
2. Removes very faint pixels and rejects the drawing if it is empty.
3. Crops the digit and resizes it so that its longest side is 20 pixels.
4. Places it on a 28 by 28 canvas and centres it using its centre of mass, which is how MNIST digits were prepared.

The prediction function shows the probability of every digit, a preview of what the model actually sees, and a message. If the confidence is 0.8 or higher, it shows the prediction; otherwise it says “Not sure” and asks the user to check.

We also added a feedback function. After a prediction, the user can choose the correct digit, and the program saves the processed image in the `feedback` folder together with the prediction, the confidence and whether it was correct, in a CSV file. These saved examples can later be used to retrain and improve the model with real handwriting from real users.

## 8. Discussion

Our experiments led to the following conclusions:

- The architecture matters. Convolutional networks were clearly better than a flat network, because they use the shape of the image.
- Data augmentation gave the biggest gain in robustness. It improved normal accuracy too, and it was essential for shifted digits.
- High accuracy alone is not enough. The confidence analysis lets us build a safer system that asks for human help when it is unsure.
- A good baseline and a fair test set made our claims easy to verify.

### Limitations

- MNIST digits are clean, centred and written by a limited group of people. Real forms may contain noise, different pens, thicker or thinner strokes, and digits written in boxes.
- Our shift test only moved digits to the right; we did not test rotation, scale or noise separately.
- The learning-rate search was short (3 epochs and 3 values), and the baseline did not fully converge.
- Each result comes from a single training run with one random seed, so small differences between models may change slightly with another seed.
- The model recognises one digit at a time. Reading whole numbers or postal codes needs an extra step to split the image into separate digits.

## 9. Conclusion

We built and compared four models for handwritten digit recognition. Our best model, a CNN with data augmentation and dropout, reached 99.42% accuracy on the test set with only 58 errors out of 10,000 images, compared with 755 errors for the logistic regression baseline. It also stayed accurate when the digits were shifted, and our confidence rule allows uncertain cases to be passed to a person. Finally, we created a drawing demo with feedback saving, so that the system can improve with real data in the future.

In future work we plan to test the model on real scanned forms, extend it to multi-digit numbers, tune more hyperparameters, and use the saved user feedback to retrain the model.

## 10. Project Files

| File | Content |
| --- | --- |
| `digit_recognition.ipynb` | Full code of the project |
| `models/best_model.keras` | Saved best model (Model C) |
| `results/model_comparison.csv` | Comparison of all models |
| `results/classification_report.txt` | Per-class metrics |
| `results/confusion_matrix.png`, `results/errors.png` | Confusion matrix and most confident mistakes |
| `results/learning_curves.png` | Training and validation loss curves |
| `results/tuning.csv` | Learning-rate tuning results |
| `results/confidence_thresholds.csv` | Confidence threshold analysis |
| `results/robustness.csv`, `results/robustness.png` | Shift robustness results |
| `feedback/` | Images and CSV saved from user feedback |
