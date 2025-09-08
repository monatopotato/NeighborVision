import numpy as np
import nnfs
import math
from nnfs.datasets import spiral_data
np.random.seed(0)

nnfs.init()

# input 
#   size = batch size
#   [size] = input
# batch size 3
# input = 4
input = [[2.1,3.3,5.5,1.1],[2.0,2.5,3.1,5.1],[4.3,2.0,3.0,1.5]]
# (x,y) x = node y = weight
# (2,4) below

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
  def calculate_losses = self.forward(output,y)
  data_loss = np.mean(sample_losses)
  return data_loss

class categorical_cross_entropy_loss_function:
  def forward(self, y_pred, y_true):
    samples = len(y_pred)
    y_pred_clipped = np.clip(y_pred, 1e-7, 1-1e-7)

    if len(y_true.shape) == 1:
      correct_confidences = y_pred_clipped[range(samples), y_true]

    elif len(y_true.shape) == 2:
      correct_confidences = np.sum(y_pred_clipped*y_true, axis = 1)

    negative_log_likelihoods = np.log(correct_confidences)
    return negative_log_likelihoods


# #       5
# #   1   4
# #   2   6   3
# #   3   2   4
# #   4   1   
# #        
# #   i  l1  l2
# layer1 = layer(4,5)
# layer2 = layer(5,2)
# layer1.forward(input)
# out1 = layer1.output
# layer2.forward(out1)
# print(layer2.output)

# layer practice + activation functions
X, y = spiral_data(100, 3)
layer1 = layer(2, 5)
layer1.forward(X)
activation1 = activation_relu()
activation1.forward(layer1.output)
layer2 = layer(5,3)
layer2.forward(activation1.output)
activation2 = activation_relu()
activation2.forward(layer2.output)
soft = softmax()
soft.soft(activation2.output)

# loss functions practice
# loss -log(highest probability
softmax_output = [[0.7, 0.1, 0.2], [0.2,0.5,0.3]]
ccelf1 = categorical_cross_entropy_loss_function()
ccelf1.calculate_loss(softmax_output)
print(ccelf1.output)