
import numpy as np
import pandas as pd
# simpler version by chatgpt
# 1. Create dataset
df = pd.DataFrame(
    [[8, 8, 4],
     [7, 9, 5],
     [6, 10, 6],
     [5, 12, 7]],
    columns=['cgpa', 'profile_score', 'lpa']
)

# 2. Initialize weights and biases
def initialize_parameters():

    parameters = {}

    parameters['W1'] = np.ones((2, 2)) * 0.1
    parameters['b1'] = np.zeros((2, 1))

    parameters['W2'] = np.ones((2, 1)) * 0.1
    parameters['b2'] = np.zeros((1, 1))

    return parameters


# 3. Forward propagation for one layer
def linear_forward(A_prev, W, b):

    Z = np.dot(W.T, A_prev) + b

    return Z


# 4. Forward propagation through the whole network
def L_layer_forward(X, parameters):

    # Input to hidden layer
    A1 = linear_forward(
        X,
        parameters['W1'],
        parameters['b1']
    )

    # Hidden layer to output layer
    y_hat = linear_forward(
        A1,
        parameters['W2'],
        parameters['b2']
    )

    return y_hat, A1


# 5. Update weights and biases using backpropagation
def update_parameters(parameters, y, y_hat, A1, X):

    lr = 0.001

    # Calculate gradients using the OLD weights
    error = y_hat - y

    dW2 = A1 * error
    db2 = error

    dA1 = parameters['W2'] * error

    dW1 = np.dot(X, dA1.T)
    db1 = dA1

    # Update all weights and biases
    parameters['W2'] -= lr * dW2
    parameters['b2'] -= lr * db2

    parameters['W1'] -= lr * dW1
    parameters['b1'] -= lr * db1


# 6. Training the neural network
parameters = initialize_parameters()

epochs = 5

for i in range(epochs):

    Loss = []

    for j in range(len(df)):

        # Take one student's inputs
        X = df[['cgpa', 'profile_score']].values[j].reshape(2, 1)

        # Take the actual LPA
        y = df['lpa'].values[j]

        # Forward propagation
        y_hat, A1 = L_layer_forward(X, parameters)

        y_hat = y_hat[0][0]

        # Calculate loss
        Loss.append((y - y_hat) ** 2)

        # Backpropagation
        update_parameters(parameters, y, y_hat, A1, X)

    print("Epoch:", i + 1, "Loss:", np.mean(Loss))


# 7. Test the trained model on all students
print("\nFinal Predictions:")

for j in range(len(df)):

    X = df[['cgpa', 'profile_score']].values[j].reshape(2, 1)

    y_hat, A1 = L_layer_forward(X, parameters)

    print(
        "Student:", j + 1,
        "| Actual LPA:", df['lpa'].values[j],
        "| Predicted LPA:", round(y_hat[0][0], 3)
    )
