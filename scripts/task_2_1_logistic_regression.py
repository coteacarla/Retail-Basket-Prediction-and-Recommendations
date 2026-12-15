import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression as SklearnLR
from task_2_1_evaluation import evaluate_and_report

from preprocessing.receipt_data import PROJECT_ROOT, chronological_split, training_feature_columns


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))


def forward_pass(X, weights, bias):
    z = np.dot(X, weights) + bias
    return sigmoid(z)


def backward_pass(X, y, predictions, weights, regularization):
    m = X.shape[0]
    error = predictions - y
    dw = np.dot(X.T, error) / m + (regularization / m) * weights
    db = np.mean(error)
    return dw, db

def train_logistic_regression(X, y, learning_rate=0.01, n_iterations=15000, regularization=0.1, 
                              early_stopping_patience=10, tol=1e-6, decay_rate=0.0, verbose=True):
    
    np.random.seed(42)
    m, n_features = X.shape
    limit = np.sqrt(1.0 / n_features)
    weights = np.random.uniform(-limit, limit, n_features)
    bias = 0.0
    
    best_loss = float('inf')
    patience_counter = 0
    loss_history = []
    
    beta1 = 0.9 
    beta2 = 0.999 
    epsilon = 1e-8
    
    m_w, v_w = np.zeros_like(weights), np.zeros_like(weights)
    m_b, v_b = 0.0, 0.0
    t = 0 
    
    current_lr = learning_rate

    for iteration in range(n_iterations):
        if decay_rate > 0:
            current_lr = learning_rate / (1 + decay_rate * iteration)

        predictions = forward_pass(X, weights, bias)
        
        predictions_clipped = np.clip(predictions, 1e-15, 1 - 1e-15)
        bce = -np.mean(y * np.log(predictions_clipped) + (1 - y) * np.log(1 - predictions_clipped))
        l2 = (regularization / (2 * m)) * np.dot(weights, weights)
        loss = bce + l2
        loss_history.append(loss)
        
        dw, db = backward_pass(X, y, predictions, weights, regularization)
        
        t += 1
        
        m_w = beta1 * m_w + (1 - beta1) * dw
        v_w = beta2 * v_w + (1 - beta2) * (dw ** 2)
        
        m_b = beta1 * m_b + (1 - beta1) * db
        v_b = beta2 * v_b + (1 - beta2) * (db ** 2)
        
        m_w_hat = m_w / (1 - beta1 ** t)
        v_w_hat = v_w / (1 - beta2 ** t)
        
        m_b_hat = m_b / (1 - beta1 ** t)
        v_b_hat = v_b / (1 - beta2 ** t)
        
        weights -= current_lr * m_w_hat / (np.sqrt(v_w_hat) + epsilon)
        bias -= current_lr * m_b_hat / (np.sqrt(v_b_hat) + epsilon)
        
        if best_loss - loss > tol:
            best_loss = loss
            patience_counter = 0
        else:
            patience_counter += 1
        
        if patience_counter >= early_stopping_patience:
            if verbose:
                print(f"Converged early at iteration {iteration}")
            break
            
        if verbose and iteration % 1000 == 0:
            print(f"Iter {iteration}: Loss {loss:.5f}")

    if verbose:
        print(f"Final loss: {loss:.5f}, Iterations: {iteration + 1}")
    return weights, bias, loss_history


def main():
    data = pd.read_csv(
        PROJECT_ROOT / "data/processed/task_2_1_crazy_schnitzel_features.csv",
        parse_dates=["receipt_time"],
    )
    train, test, cutoff = chronological_split(data)
    columns = training_feature_columns(train, ["id_bon", "receipt_time", "y"])
    scaler = StandardScaler()
    X_train = scaler.fit_transform(train[columns])
    X_test = scaler.transform(test[columns])
    y_train = train["y"].to_numpy()
    y_test = test["y"].to_numpy()

    print(f"Task 2.1: cutoff {cutoff}; train {len(train)}, test {len(test)}")
    weights, bias, _ = train_logistic_regression(X_train, y_train)
    custom_probabilities = forward_pass(X_test, weights, bias)
    reference = SklearnLR(max_iter=15000, C=10.0)
    reference.fit(X_train, y_train)
    reference_probabilities = reference.predict_proba(X_test)[:, 1]
    metrics = evaluate_and_report(
        y_train, y_test, custom_probabilities >= 0.5, custom_probabilities,
        reference_probabilities >= 0.5, reference_probabilities, weights, columns,
    )
    metrics.insert(0, "test_start", cutoff)
    metrics.insert(1, "train_receipts", len(train))
    metrics.insert(2, "test_receipts", len(test))
    metrics.insert(3, "test_positives", int(y_test.sum()))
    metrics.to_csv(PROJECT_ROOT / "results/task_2_1_metrics.csv", index=False)


if __name__ == "__main__":
    main()
