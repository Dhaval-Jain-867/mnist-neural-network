import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split



import functions

# DATA COLLECTION
train_df = pd.read_csv('../data/train.csv')
test_df = pd.read_csv('../data/test.csv')

print("Training dataset shape: ", train_df.shape)
print("Testing dataset", test_df.shape)

X = train_df.drop("label", axis=1).values.astype(np.float32)/255.0
y = train_df["label"].values
y = np.eye(10)[y] # converting the output in one hot encoding for cross entropy loss
X_train, X_val, y_train, y_val = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# INITIALIZATION
num_samples = X_train.shape[0]

INPUT_SIZE = 784
HIDDEN_1_SIZE = 128
HIDDEN_2_SIZE = 64
OUTPUT_SIZE = 10

weights_input_hidden_1 = np.random.randn(INPUT_SIZE, HIDDEN_1_SIZE) * np.sqrt(2 / INPUT_SIZE)
weights_hidden_1_hidden_2 = np.random.randn(HIDDEN_1_SIZE, HIDDEN_2_SIZE) * np.sqrt(2 / HIDDEN_1_SIZE)
weights_hidden_2_output = np.random.randn(HIDDEN_2_SIZE, OUTPUT_SIZE) * np.sqrt(1 / HIDDEN_2_SIZE)

bias_hidden_1 = np.zeros((1, HIDDEN_1_SIZE))
bias_hidden_2 = np.zeros((1, HIDDEN_2_SIZE))
bias_output = np.zeros((1, OUTPUT_SIZE))

# FORWARD PASS

def forward(X) :

    # Input to hidden layer 1
    z_hidden_1 = np.dot(X, weights_input_hidden_1) + bias_hidden_1
    a_hidden_1 = functions.relu(z_hidden_1) # Shape (m, 128)

    # Hidden layer 1 to hidden layer 2
    z_hidden_2 = np.dot(a_hidden_1, weights_hidden_1_hidden_2) + bias_hidden_2
    a_hidden_2 = functions.relu(z_hidden_2) # Shape (m, 64)

    # Hidden layer 2 to output
    z_output = np.dot(a_hidden_2, weights_hidden_2_output) + bias_output
    a_output = functions.softmax(z_output) # Shape (m, 10)

    return a_output, z_output, a_hidden_2, z_hidden_2, a_hidden_1, z_hidden_1

# BACKPROPAGATION

def backward(X, y, a_output, z_output, a_hidden_2, z_hidden_2, a_hidden_1, z_hidden_1, learning_rate) :

    global weights_input_hidden_1, weights_hidden_1_hidden_2, weights_hidden_2_output, bias_hidden_1, bias_hidden_2, bias_output
    m = X.shape[0]
    # OUTPUT LAYER
    loss = functions.cross_entropy_loss(y, a_output)
    output_delta = a_output - y # Shape (m, 10)
    grad_weights_hidden_2_output = np.dot(a_hidden_2.T, output_delta)/m # T(m, 64) . (m, 10) = (64, 10)
    grad_bias_hidden_2_output = np.mean(output_delta, axis=0, keepdims=True) # Shape (1, 10)

    # HIDDEN LAYER 2
    hidden_2_error = np.dot(output_delta, weights_hidden_2_output.T) # (m, 10) . T(64, 10) = (m, 64)
    hidden_2_delta = hidden_2_error * functions.relu_derivative(z_hidden_2) # Shape (m, 64)
    grad_weights_hidden_1_hidden_2 = np.dot(a_hidden_1.T, hidden_2_delta)/m # T(m, 128) . (m, 64) = (128, 64)
    grad_bias_hidden_1_hidden_2 = np.mean(hidden_2_delta, axis=0, keepdims=True) # Shape (1, 64)

    # HIDDEN LAYER 1
    hidden_1_error = np.dot(hidden_2_delta, weights_hidden_1_hidden_2.T) # (m, 64) . T(128, 64) = (m, 128)
    hidden_1_delta = hidden_1_error * functions.relu_derivative(z_hidden_1) # Shape (m, 128)
    grad_weights_input_hidden_1 = np.dot(X.T, hidden_1_delta)/m # T(m, 784) . (m, 128) = (784, 128)
    grad_bias_input_hidden_1 = np.mean(hidden_1_delta, axis=0, keepdims=True) # Shape (1, 128)

    # UPDATING WEIGHTS AND BIASES
    weights_hidden_2_output -= learning_rate*grad_weights_hidden_2_output
    bias_output -= learning_rate*grad_bias_hidden_2_output

    weights_hidden_1_hidden_2 -= learning_rate*grad_weights_hidden_1_hidden_2
    bias_hidden_2 -= learning_rate*grad_bias_hidden_1_hidden_2
    
    weights_input_hidden_1 -= learning_rate*grad_weights_input_hidden_1
    bias_hidden_1 -= learning_rate*grad_bias_input_hidden_1

    return loss

EPOCHS = 50
batch_size = 64

learning_rate = 0.005
loss_history = []
val_loss_history = []
val_accuracy_history = []

for epoch in range(EPOCHS) :
    indices = np.random.permutation(num_samples)
    X_shuffled = X_train[indices]
    y_shuffled = y_train[indices]   

    epoch_loss = 0
    num_batches = 0

    # print(f"Epoch {epoch+1} started")
    for i in range(0, num_samples, batch_size) :
        X_batch = X_shuffled[i: i+batch_size]
        y_batch = y_shuffled[i: i+batch_size]

        m = X_batch.shape[0]
        a_o, z_o, a_h2, z_h2, a_h1, z_h1 = forward(X_batch)
        batch_loss = backward(X_batch, y_batch, a_o, z_o, a_h2, z_h2, a_h1, z_h1, learning_rate)
        epoch_loss += batch_loss
        num_batches += 1

        # print(f"Epoch {epoch+1}, batch {i+1} complete")
    

    print(f"Epoch {epoch + 1}, Loss: {epoch_loss / num_batches:.4f}")
    loss_history.append(epoch_loss / num_batches)

    # Forward propagation
    val_predictions, *_ = forward(X_val)
    # Calculate validation loss
    val_loss = functions.cross_entropy_loss(y_val, val_predictions)
    val_loss_history.append(val_loss)
    
    # Calculate validation accuracy
    predicted_labels = np.argmax(val_predictions, axis=1)
    actual_labels = np.argmax(y_val, axis=1)
    
    val_accuracy = np.mean(predicted_labels == actual_labels)
    val_accuracy_history.append(val_accuracy)
    
    print(f"Validation Loss: {val_loss:.4f}")
    print(f"Validation Accuracy: {val_accuracy * 100:.2f}%")



epochs = range(1, len(loss_history) + 1)

# GRAPH 1: Training Loss vs Validation Loss
plt.figure(figsize=(10, 5))

plt.plot(epochs, loss_history, linewidth=1.5, label="Training Loss")
plt.plot(epochs, val_loss_history, linewidth=1.5, label="Validation Loss")

plt.xlabel("Epoch", fontsize=12)
plt.ylabel("Cross-Entropy Loss", fontsize=12)
plt.title("Training Loss vs Validation Loss", fontsize=14)

plt.xticks(epochs)
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()
plt.show()


# GRAPH 2: Validation Accuracy
plt.figure(figsize=(10, 5))

plt.plot(
    epochs,
    np.array(val_accuracy_history) * 100,
    linewidth=1.5,
    label="Validation Accuracy"
)

plt.xlabel("Epoch", fontsize=12)
plt.ylabel("Accuracy (%)", fontsize=12)
plt.title("Validation Accuracy Over Time", fontsize=14)

plt.xticks(epochs)
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()
plt.show()
