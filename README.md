# Handwritten Digit Recognition with a Neural Network

Two models trained on MNIST for 5 epochs each with TensorFlow/Keras: a dense network and a small CNN.

## Results

| Model | Test accuracy | Test images wrong (of 10,000) |
|---|---|---|
| Dense (Flatten, Dense 128 ReLU, Dense 10 softmax) | 97.53% | 247 |
| CNN (two Conv2D + MaxPooling blocks, Dense 128, Dense 10) | **98.62%** | 138 |

**The CNN is better, by 1.09 percentage points** (about 44% fewer errors). Its convolution layers learn local shapes such as edges and curves, while the dense network flattens the image and loses that 2D structure.

Test accuracy is measured on the 10,000 test images. Validation uses 10% of the training set.

## Sample digits
![Ten sample digits](images/samples.png)

## Dense network
![Dense accuracy and loss](images/dense_history.png)

Mild overfitting: final training accuracy is 98.39% against 97.62% validation accuracy. Validation loss is still falling at epoch 5.

## CNN
![CNN accuracy and loss](images/cnn_history.png)

Clearer overfitting: validation loss is lowest at epoch 2 (0.0462) and rises to 0.0602 by epoch 5, while training loss keeps falling. Early stopping or dropout could help (not tested).

## Mistakes made by the CNN
![Five wrong predictions](images/mistakes.png)

## How to run
Open `mnist_digit_recognition.ipynb` in Google Colab and choose **Runtime > Run all**. A GPU runtime is faster but not required. Results may differ slightly between runs.
