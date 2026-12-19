import matplotlib.pyplot as plt
import numpy as np

def relu(x) :
    # THIS WON'T WORK WITH NUMPY ARRAYS
    # if x < 0:
    #     return 0
    # else :
    #     return x
    return np.maximum(0, x)

def relu_derivative(x) :
    # THIS WON'T WORK WITH NUMPY ARRAYS
    # if x < 0 :
    #     return 0
    # else :
    #     return 1
    return (x > 0).astype(np.float32)

def softmax(x) :
    # THIS WON'T WORK FOR MULTIDIMENSIONAL INPUTS AND NUMERICALLY UNSTABLE (e^x can be very large)
    # arr = np.exp(x)
    # s = arr.sum()
    # return arr/s
    exp_x = np.exp(x - np.max(x, axis=1, keepdims=True))
    return exp_x / np.sum(exp_x, axis=1, keepdims=True)

def softmax_derivative(x):
    # x is the output of softmax (probabilities)
    s = x.reshape(-1, 1)
    jacobian = np.diagflat(s) - np.dot(s, s.T)
    return jacobian

def cross_entropy_loss(y, a_output):
    epsilon = 1e-12  # Prevent log(0)
    a_output = np.clip(a_output, epsilon, 1.0 - epsilon)
    loss = -np.sum(y * np.log(a_output)) / y.shape[0]

    return loss

def visualize_input(num, value) :
    plt.imshow(num.reshape(28, 28), cmap="gray")
    plt.title(f"Label: {value}")
    plt.axis("off")
    plt.show()