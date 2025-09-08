import math
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import random
np.random.seed(0)

# Load the CSV file
file_path = "structured_evenly_distributed_dataset.csv"  
file2 = "validation_evenly_distributed_dataset.csv"
df = pd.read_csv(file_path)
df2 = pd.read_csv(file2)

# Convert the DataFrame to a NumPy array
data_array = df.to_numpy()
data_array2 = df2.to_numpy()

# Split the array
inputs = data_array[:, 0:10] 
outputs = data_array[:, 10] 

inputs2 = data_array2[:, 0:10] 
outputs2 = data_array2[:, 10] 

# Convert to lists if needed
X = inputs.tolist()
y = outputs.tolist()

X2 = inputs2.tolist()
y2 = outputs2.tolist()

y = [int(x) for x in y]

X = np.array(X)
y = np.array(y)

y2 = [int(x) for x in y2]

X2 = np.array(X2)
y2 = np.array(y2)

plt.ion()  
fig, ax = plt.subplots()
x_data, y_data = [], []
line, = ax.plot(x_data, y_data, 'b-', label="loss")
ax.set_xlabel("Step")
ax.set_ylabel("loss")
ax.set_title("Live loss")
ax.legend()
ax.grid(True)

class layer:
  def __init__(self, inputs, neurons):
    self.weights = 0.1*np.random.randn(inputs, neurons)
    self.biases = np.random.randn(1, neurons)
    pass

  def forward(self, inputs):
    self.output = np.dot(inputs, self.weights) + self.biases

class activation_layer:
  def forward(self, inputs):
    self.output = np.maximum(0, inputs)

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
  layer1 = layer(10, 8)
  activation1 = activation_layer()
  layer2 = layer(8,4)
  activation2 = activation_layer()
  layer3 = layer(4,10)
  activation3 = activation_layer()
  # layer4 = layer(32, 16)
  # activation4 = activation_layer()
  # layer5 = layer(16,10)
  # activation5 = activation_layer()


  lowest = 999999999999
  highest = 0
  layer1_bias = layer1.biases
  layer1_weights = layer1.weights
  layer2_bias = layer2.biases
  layer2_weights = layer2.weights
  layer3_bias = layer3.biases
  layer3_weights = layer3.weights
  # layer4_bias = layer4.biases
  # layer4_weights = layer4.weights
  # layer5_bias = layer5.biases
  # layer5_weights = layer5.weights

  for i in range(steps):
    random_double1 = random.uniform(0.03, 0.08)
    random_double2 = random.uniform(0.03, 0.08)
    random_double3 = random.uniform(0.03, 0.08)
    # random_double4 = random.uniform(0.01, 0.15)
    # random_double5 = random.uniform(0.01, 0.15)

    layer1.biases += random_double1 * np.random.randn(1,8)
    layer1.weights += random_double1 * np.random.randn(10,8)
    layer2.biases += random_double2 * np.random.randn(1,4)
    layer2.weights += random_double2 * np.random.randn(8,4)
    layer3.biases += random_double3 * np.random.randn(1,10)
    layer3.weights += random_double3 * np.random.randn(4,10)
    # layer4.biases += random_double4 * np.random.randn(1,16)
    # layer4.weights += random_double4 * np.random.randn(32,16)
    # layer5.biases += random_double5 * np.random.randn(1,10)
    # layer5.weights += random_double5 * np.random.randn(16,10)

    layer1.forward(X)
    activation1.forward(layer1.output)
    layer2.forward(activation1.output)
    activation2.forward(layer2.output)
    layer3.forward(activation2.output)
    activation3.forward(layer3.output)
    # layer4.forward(activation3.output)
    # activation4.forward(layer4.output)
    # layer5.forward(activation4.output)
    # activation5.forward(layer5.output)

    soft1 = softmax()
    soft1.soft(activation3.output)
    
    predictions = np.argmax(soft1.output, axis = 1)
    accuracy = np.mean(predictions == y)


    loss_function = Loss_CategoricalCrossentropy()
    loss = loss_function.calculate(activation3.output, y)
  

    if (loss < lowest):
      layer1_bias = layer1.biases
      layer1_weights = layer1.weights
      layer2_bias = layer2.biases
      layer2_weights = layer2.weights
      layer3_bias = layer3.biases
      layer3_weights = layer3.weights
      # layer4_bias = layer4.biases
      # layer4_weights = layer4.weights
      # layer5_bias = layer5.biases
      # layer5_weights = layer5.weights
      print("\n", "loss: ", loss, " acc: ", accuracy, " step #: ", i)

      highest = accuracy

    else:
      layer1.biases = layer1_bias
      layer1.weights = layer1_weights
      layer2.biases = layer2_bias
      layer2.weights = layer2_weights
      layer3.biases = layer3_bias
      layer3.weights = layer3_weights
      # layer4.biases = layer4_bias
      # layer4.weights = layer4_weights
      # layer5.biases = layer5_bias
      # layer5.weights = layer5_weights

    
    x_data.append(i)
    y_data.append(loss)
    line.set_xdata(x_data)
    line.set_ydata(y_data)
    ax.relim()  
    ax.autoscale_view()

    plt.pause(0.001)



train(5000)



import numpy as np

import numpy as np

def test_class_patterns():
    test_cases = [
        # Test cases: (input_array, expected_output)
        ([0.1, 0.2, 0.3, 0.4, 0.5, 0.1, 0.2, 0.3, 0.4, 0.5], 0),  # Sum of first 5 < 2.5
        ([0.6, 0.6, 0.6, 0.6, 0.6, 0.1, 0.2, 0.3, 0.4, 0.5], 1),  # Sum of first 5 between 2.5 and 5
        ([1.0, 1.0, 1.0, 1.0, 1.0, 0.1, 0.2, 0.3, 0.4, 0.5], 2),  # Sum of first 5 > 5
        ([0.1, 0.1, 0.1, 0.1, 0.1, 0.9, 0.1, 0.1, 0.1, 0.1], 3),  # Max feature value > 0.8
        ([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.0], 4),  # Min feature value < 0.2
    ]

    def determine_class(array):
        # Apply the same rules used to generate the dataset
        if np.sum(array[:5]) < 2.5:
            return 0
        elif 2.5 <= np.sum(array[:5]) <= 5:
            return 1
        elif np.sum(array[:5]) > 5:
            return 2
        elif np.max(array) > 0.8:
            return 3
        elif np.min(array) < 0.2:
            return 4

    results = []
    for i, (input_array, expected_output) in enumerate(test_cases):
        predicted_output = determine_class(input_array)
        results.append((input_array, expected_output, predicted_output))

    return results


# Run the test cases
test_results = test_class_patterns()

# Display the results
for i, (input_array, expected_output, predicted_output) in enumerate(test_results):
    print(f"Test Case {i+1}:")
    print(f"  Input: {input_array}")
    print(f"  Expected Output: {expected_output}")
    print(f"  Predicted Output: {predicted_output}")
    print(f"  Result: {'PASS' if expected_output == predicted_output else 'FAIL'}\n")


# Run the test function
print(test_class_patterns())
