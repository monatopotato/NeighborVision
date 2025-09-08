import numpy as np
import nnfs
import math
from nnfs.datasets import spiral_data

np.random.seed(0)

nnfs.init()

class layer:
  def __init__(self, batch, neurons):
    self.weights = 0.1*np.random.randn(batch, neurons)
    self.biases = np.zeros((1, neurons))
    pass

  def forward(self, batch):
    self.output = np.dot(batch, self.weights) + self.biases

class activation_relu:
  def forward(self, input):
    self.output = np.maximum(0, input)
  
class softmax:
  def soft(self, input):
    exp1 = np.exp(input-np.max(input, axis = 1, keepdims=True))
    probabilities = exp1 / np.sum(exp1, axis=1, keepdims=True)
    
    self.output = probabilities

class Loss:
  def calculate(self, output, y):
    sample_losses = self.forward(output, y)
    data_loss = np.mean(sample_losses)
    return data_loss

class Loss_CategoricalCrossentropy(Loss):
  def forward(self, y_pred, y_true):
    samples = len(y_pred)
    y_pred_clipped = np.clip(y_pred, 1e-7, 1-1e-7)

    if len(y_true.shape) == 1:
      correct_confidences = y_pred_clipped[range(samples), y_true]

    elif len(y_true.shape) == 2:
      correct_confidences = np.sum(y_pred_clipped*y_true, axis = 1)

    negative_log_likelihoods = -np.log(correct_confidences)
    return negative_log_likelihoods




def train(steps):
  X, y = spiral_data(100, 3)
  layer1 = layer(2, 3)
  activation1 = activation_relu()
  layer2 = layer(3,3)
  activation2 = activation_relu()

  lowest = 999999999999
  layer1_bias = layer1.biases
  layer1_weights = layer1.weights
  layer2_bias = layer2.biases
  layer2_weights = layer2.weights

  for i in range(steps):
    layer1.biases += 0.05 * np.random.randn(1,3)
    layer1.weights += 0.05 * np.random.randn(2,3)
    layer2.biases += 0.05 * np.random.randn(1,3)
    layer2.weights += 0.05 * np.random.randn(3,3)

    layer1.forward(X)
    activation1.forward(layer1.output)
    layer2.forward(activation1.output)
    activation2.forward(layer2.output)
    
    loss_function = Loss_CategoricalCrossentropy()
    loss = loss_function.calculate(activation2.output, y)
  

    if (loss < lowest):
      layer1_bias = layer1.biases
      layer1_weights = layer1.weights
      layer2_bias = layer2.biases
      layer2_weights = layer2.weights
      print("\n",loss)

      lowest = loss

    else:
      layer1.biases = layer1_bias
      layer1.weights = layer1_weights
      layer2.biases = layer2_bias
      layer2.weights = layer2_weights


train(100000)



