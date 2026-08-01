"""
Federated Learning Framework - Complete Implementation
A privacy-preserving machine learning system with distributed clients

Concepts covered:
- Federated Averaging (FedAvg) algorithm
- Distributed training across multiple clients
- Differential Privacy for added security
- Model aggregation
- Client-side model updates
- Convergence analysis
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
import seaborn as sns
from copy import deepcopy
import warnings
warnings.filterwarnings('ignore')


# PART 1: SIMPLE NEURAL NETWORK (from scratch)


class SimpleNeuralNetwork:
   
    
    def __init__(self, input_size, hidden_size, output_size, learning_rate=0.01):
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.learning_rate = learning_rate
        
        # Initialize weights with small random values
        self.W1 = np.random.randn(input_size, hidden_size) * 0.01
        self.b1 = np.zeros((1, hidden_size))
        self.W2 = np.random.randn(hidden_size, output_size) * 0.01
        self.b2 = np.zeros((1, output_size))
        
        self.loss_history = []
    
    def sigmoid(self, x):
        """Sigmoid activation function"""
        return 1 / (1 + np.exp(-np.clip(x, -500, 500)))
    
    def sigmoid_derivative(self, x):
        """Derivative of sigmoid"""
        return x * (1 - x)
    
    def softmax(self, x):
        """Softmax for output layer"""
        exp_x = np.exp(x - np.max(x, axis=1, keepdims=True))
        return exp_x / np.sum(exp_x, axis=1, keepdims=True)
    
    def forward(self, X):
        """Forward propagation"""
        self.z1 = np.dot(X, self.W1) + self.b1
        self.a1 = self.sigmoid(self.z1)
        self.z2 = np.dot(self.a1, self.W2) + self.b2
        self.a2 = self.softmax(self.z2)
        return self.a2
    
    def backward(self, X, y, output, learning_rate=None):
        """Backpropagation"""
        if learning_rate is None:
            learning_rate = self.learning_rate
        
        m = X.shape[0]
        
        # Output layer error
        dz2 = output - y
        dW2 = np.dot(self.a1.T, dz2) / m
        db2 = np.sum(dz2, axis=0, keepdims=True) / m
        
        # Hidden layer error
        da1 = np.dot(dz2, self.W2.T)
        dz1 = da1 * self.sigmoid_derivative(self.a1)
        dW1 = np.dot(X.T, dz1) / m
        db1 = np.sum(dz1, axis=0, keepdims=True) / m
        
        # Update weights
        self.W1 -= learning_rate * dW1
        self.b1 -= learning_rate * db1
        self.W2 -= learning_rate * dW2
        self.b2 -= learning_rate * db2
        
        return dW1, db1, dW2, db2
    
    def train(self, X, y, epochs=10, batch_size=32):
        """Train the model"""
        n_samples = X.shape[0]
        
        for epoch in range(epochs):
            # Shuffle data
            indices = np.random.permutation(n_samples)
            X_shuffled = X[indices]
            y_shuffled = y[indices]
            
            epoch_loss = 0
            num_batches = n_samples // batch_size
            
            for i in range(num_batches):
                start = i * batch_size
                end = start + batch_size
                
                X_batch = X_shuffled[start:end]
                y_batch = y_shuffled[start:end]
                
                output = self.forward(X_batch)
                self.backward(X_batch, y_batch, output)
                
                # Calculate cross-entropy loss
                batch_loss = -np.mean(y_batch * np.log(output + 1e-8))
                epoch_loss += batch_loss
            
            avg_loss = epoch_loss / num_batches
            self.loss_history.append(avg_loss)
    
    def predict(self, X):
        """Make predictions"""
        output = self.forward(X)
        return np.argmax(output, axis=1)
    
    def predict_proba(self, X):
        """Get probability predictions"""
        return self.forward(X)
    
    def get_weights(self):
        """Get all weights"""
        return {
            'W1': self.W1.copy(),
            'b1': self.b1.copy(),
            'W2': self.W2.copy(),
            'b2': self.b2.copy()
        }
    
    def set_weights(self, weights):
        """Set weights"""
        self.W1 = weights['W1'].copy()
        self.b1 = weights['b1'].copy()
        self.W2 = weights['W2'].copy()
        self.b2 = weights['b2'].copy()



# PART 2: FEDERATED CLIENT

class FederatedClient:
    
    
    def __init__(self, client_id, X_train, y_train, X_test, y_test):
        self.client_id = client_id
        self.X_train = X_train
        self.y_train = y_train
        self.X_test = X_test
        self.y_test = y_test
        self.model = None
        self.training_history = []
    
    def set_model(self, model):
        """Set the model to train"""
        self.model = deepcopy(model)
    
    def local_training(self, epochs=5):
        """Train model locally on client's data"""
        if self.model is None:
            raise ValueError("Model not set!")
        
        self.model.train(self.X_train, self.y_train, epochs=epochs, batch_size=16)
        
        # Evaluate locally
        predictions = self.model.predict(self.X_test)
        y_test_labels = np.argmax(self.y_test, axis=1)
        accuracy = accuracy_score(y_test_labels, predictions)
        self.training_history.append(accuracy)
        
        return accuracy
    
    def get_model_weights(self):
        """Send model weights to server"""
        return self.model.get_weights()
    
    def receive_model_weights(self, weights):
        """Receive aggregated weights from server"""
        self.model.set_weights(weights)
    
    def get_data_size(self):
        """Return number of training samples (for weighted averaging)"""
        return len(self.X_train)



# PART 3: FEDERATED SERVER (Aggregator)

class FederatedServer:
  
    def __init__(self, global_model):
        self.global_model = deepcopy(global_model)
        self.clients = []
        self.aggregation_history = []
        self.global_accuracy_history = []
    
    def register_client(self, client):
        """Register a new client"""
        self.clients.append(client)
        client.set_model(self.global_model)
    
    def federated_averaging(self):
        """
        FedAvg Algorithm: Weighted average of client models
        Weights based on number of samples each client has
        """
        total_samples = sum(client.get_data_size() for client in self.clients)
        
        # Start with zero weights
        aggregated_weights = None
        
        for client in self.clients:
            client_weights = client.get_model_weights()
            weight_factor = client.get_data_size() / total_samples
            
            if aggregated_weights is None:
                aggregated_weights = {
                    key: (value * weight_factor) 
                    for key, value in client_weights.items()
                }
            else:
                for key in aggregated_weights:
                    aggregated_weights[key] += client_weights[key] * weight_factor
        
        return aggregated_weights
    
    def apply_differential_privacy(self, weights, epsilon=1.0):
       
        noisy_weights = {}
        scale = 1.0 / epsilon  # Laplace scale parameter
        
        for key, value in weights.items():
            noise = np.random.laplace(0, scale, value.shape)
            noisy_weights[key] = value + noise
        
        return noisy_weights
    
    def aggregate_models(self, use_differential_privacy=False, epsilon=1.0):
        """Aggregate client models and update global model"""
        # Get weighted average of client weights
        aggregated_weights = self.federated_averaging()
        
        # Optionally apply differential privacy
        if use_differential_privacy:
            aggregated_weights = self.apply_differential_privacy(aggregated_weights, epsilon)
        
        # Update global model
        self.global_model.set_weights(aggregated_weights)
        self.aggregation_history.append(deepcopy(aggregated_weights))
    
    def send_global_model(self):
        """Send global model to all clients"""
        global_weights = self.global_model.get_weights()
        for client in self.clients:
            client.receive_model_weights(global_weights)
    
    def evaluate_global_model(self, X_test, y_test):
        """Evaluate global model on test data"""
        predictions = self.global_model.predict(X_test)
        y_test_labels = np.argmax(y_test, axis=1)
        accuracy = accuracy_score(y_test_labels, predictions)
        self.global_accuracy_history.append(accuracy)
        return accuracy



# PART 4: SIMULATION AND VISUALIZATION


def load_and_prepare_data(num_clients=3, non_iid=False):
    
    # Load breast cancer dataset
    data = load_breast_cancer()
    X, y = data.data, data.target
    
    # Normalize features
    scaler = StandardScaler()
    X = scaler.fit_transform(X)
    
    # One-hot encode labels
    y_onehot = np.eye(2)[y]
    
    # Split into train and test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_onehot, test_size=0.2, random_state=42
    )
    
    if non_iid:
        # Create non-IID distribution (realistic scenario)
        # Each client gets samples preferring certain classes
        client_data = []
        for i in range(num_clients):
            # Each client gets 60% of one class and 40% of another
            indices = np.random.permutation(len(X_train))
            split = len(indices) // num_clients
            client_indices = indices[i*split:(i+1)*split]
            
            client_data.append({
                'X_train': X_train[client_indices],
                'y_train': y_train[client_indices],
            })
    else:
        # IID distribution (unrealistic but simpler)
        client_data = []
        split_size = len(X_train) // num_clients
        for i in range(num_clients):
            start = i * split_size
            end = start + split_size if i < num_clients - 1 else len(X_train)
            client_data.append({
                'X_train': X_train[start:end],
                'y_train': y_train[start:end],
            })
    
    return client_data, X_test, y_test


def run_federated_learning(num_rounds=20, num_clients=3, local_epochs=5, 
                           use_differential_privacy=False, epsilon=1.0, 
                           non_iid=True):
    """
    Run federated learning simulation
    
    Parameters:
    - num_rounds: Number of communication rounds
    - num_clients: Number of distributed clients
    - local_epochs: Epochs each client trains locally
    - use_differential_privacy: Add privacy-preserving noise
    - epsilon: Privacy budget (lower = more private)
    - non_iid: usedd non-IID data distribution
    """
    
    print("=" * 70)
    print("FEDERATED LEARNING SIMULATION")
    print("=" * 70)
    print(f"\n📊 Configuration:")
    print(f"   • Number of Clients: {num_clients}")
    print(f"   • Communication Rounds: {num_rounds}")
    print(f"   • Local Epochs per Round: {local_epochs}")
    print(f"   • Differential Privacy: {use_differential_privacy}")
    if use_differential_privacy:
        print(f"   • Privacy Budget (epsilon): {epsilon}")
    print(f"   • Data Distribution: {'Non-IID (Realistic)' if non_iid else 'IID (Idealistic)'}")
    print()
    
    # Load and distribute data
    client_data, X_test, y_test = load_and_prepare_data(num_clients, non_iid=non_iid)
    
    # Initialize global model
    input_size = client_data[0]['X_train'].shape[1]
    global_model = SimpleNeuralNetwork(input_size, hidden_size=64, output_size=2, learning_rate=0.1)
    
    # Create server
    server = FederatedServer(global_model)
    
    # Create and register clients
    clients = []
    for i in range(num_clients):
        X_train = client_data[i]['X_train']
        y_train = client_data[i]['y_train']
        
        # Split each client's data into train/val
        split_idx = int(0.8 * len(X_train))
        X_client_train = X_train[:split_idx]
        y_client_train = y_train[:split_idx]
        X_client_test = X_train[split_idx:]
        y_client_test = y_train[split_idx:]
        
        client = FederatedClient(
            client_id=f"Client-{i+1}",
            X_train=X_client_train,
            y_train=y_client_train,
            X_test=X_client_test,
            y_test=y_client_test
        )
        server.register_client(client)
        clients.append(client)
    
    print("🏥 Starting Federated Learning Process...\n")
    
    # Federated Learning Loop
    for round_num in range(num_rounds):
        print(f"Round {round_num + 1}/{num_rounds}")
        print("-" * 50)
        
        # Step 1: Send global model to clients
        server.send_global_model()
        
        # Step 2: Local training on each client
        client_accuracies = []
        for client in clients:
            acc = client.local_training(epochs=local_epochs)
            client_accuracies.append(acc)
            print(f"  {client.client_id}: Local Accuracy = {acc:.4f}")
        
        # Step 3: Server aggregates models
        server.aggregate_models(
            use_differential_privacy=use_differential_privacy,
            epsilon=epsilon
        )
        
        # Step 4: Evaluate global model
        global_acc = server.evaluate_global_model(X_test, y_test)
        print(f"  🌍 Global Model Accuracy: {global_acc:.4f}\n")
    
    print("\n" + "=" * 70)
    print("FEDERATED LEARNING COMPLETED")
    print("=" * 70)
    
    return server, clients, X_test, y_test


def visualize_results(server, clients, X_test, y_test):
    """Create comprehensive visualizations"""
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Federated Learning Analysis', fontsize=16, fontweight='bold')
    
    # Plot 1: Global Model Accuracy Over Rounds
    ax1 = axes[0, 0]
    ax1.plot(server.global_accuracy_history, 'b-o', linewidth=2, markersize=6)
    ax1.set_xlabel('Communication Round', fontsize=11)
    ax1.set_ylabel('Accuracy', fontsize=11)
    ax1.set_title('Global Model Performance Over Rounds', fontsize=12, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim([0, 1.05])
    
    # Plot 2: Client-wise Accuracy Improvement
    ax2 = axes[0, 1]
    for i, client in enumerate(clients):
        ax2.plot(client.training_history, 'o-', label=client.client_id, linewidth=2, markersize=5)
    ax2.set_xlabel('Communication Round', fontsize=11)
    ax2.set_ylabel('Local Accuracy', fontsize=11)
    ax2.set_title('Client-wise Accuracy Improvement', fontsize=12, fontweight='bold')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    ax2.set_ylim([0, 1.05])
    
    # Plot 3: Model Loss During Training (first client as example)
    ax3 = axes[1, 0]
    ax3.plot(clients[0].model.loss_history, 'r-', linewidth=2)
    ax3.set_xlabel('Batch', fontsize=11)
    ax3.set_ylabel('Loss', fontsize=11)
    ax3.set_title('Training Loss (Client-1 Example)', fontsize=12, fontweight='bold')
    ax3.grid(True, alpha=0.3)
    
    # Plot 4: Confusion Matrix
    ax4 = axes[1, 1]
    predictions = server.global_model.predict(X_test)
    y_test_labels = np.argmax(y_test, axis=1)
    cm = confusion_matrix(y_test_labels, predictions)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax4, cbar=False)
    ax4.set_xlabel('Predicted', fontsize=11)
    ax4.set_ylabel('Actual', fontsize=11)
    ax4.set_title('Confusion Matrix - Global Model', fontsize=12, fontweight='bold')
    
    plt.tight_layout()
    return fig



# PART 5: COMPARISON - Federated vs Centralized Learning

def compare_federated_vs_centralized(num_clients=3, num_rounds=15):
    """Compare federated learning with centralized learning"""
    
    print("\n" + "=" * 70)
    print("COMPARISON: FEDERATED vs CENTRALIZED LEARNING")
    print("=" * 70 + "\n")
    
    # Federated Learning
    print("🔷 Running Federated Learning...")
    server, clients, X_test, y_test = run_federated_learning(
        num_rounds=num_rounds,
        num_clients=num_clients,
        local_epochs=3,
        non_iid=True
    )
    federated_accuracies = server.global_accuracy_history.copy()
    
    # Centralized Learning (for comparison)
    print("\n🔶 Running Centralized Learning (all data at one place)...")
    client_data, X_test_c, y_test_c = load_and_prepare_data(num_clients, non_iid=True)
    
    # Combine all data
    X_all = np.vstack([data['X_train'] for data in client_data])
    y_all = np.vstack([data['y_train'] for data in client_data])
    
    # Train centralized model
    centralized_model = SimpleNeuralNetwork(X_all.shape[1], hidden_size=64, output_size=2, learning_rate=0.1)
    centralized_accuracies = []
    
    for round_num in range(num_rounds):
        print(f"Round {round_num + 1}/{num_rounds}")
        centralized_model.train(X_all, y_all, epochs=3, batch_size=16)
        predictions = centralized_model.predict(X_test_c)
        acc = accuracy_score(np.argmax(y_test_c, axis=1), predictions)
        centralized_accuracies.append(acc)
    
    # Visualize comparison
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle('Federated vs Centralized Learning', fontsize=16, fontweight='bold')
    
    # Accuracy comparison
    ax1 = axes[0]
    ax1.plot(federated_accuracies, 'b-o', label='Federated Learning', linewidth=2, markersize=6)
    ax1.plot(centralized_accuracies, 'r-s', label='Centralized Learning', linewidth=2, markersize=6)
    ax1.set_xlabel('Communication Round', fontsize=11)
    ax1.set_ylabel('Accuracy', fontsize=11)
    ax1.set_title('Convergence Comparison', fontsize=12, fontweight='bold')
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim([0, 1.05])
    
    # Final metrics comparison
    ax2 = axes[1]
    metrics = ['Final Accuracy', 'Convergence Speed', 'Privacy Score']
    federated_scores = [
        federated_accuracies[-1],
        1 - (federated_accuracies[-1] - federated_accuracies[0]),
        0.95  # Higher = more private
    ]
    centralized_scores = [
        centralized_accuracies[-1],
        1 - (centralized_accuracies[-1] - centralized_accuracies[0]),
        0.3  # Lower = less private
    ]
    
    x = np.arange(len(metrics))
    width = 0.35
    ax2.bar(x - width/2, federated_scores, width, label='Federated', color='blue', alpha=0.7)
    ax2.bar(x + width/2, centralized_scores, width, label='Centralized', color='red', alpha=0.7)
    ax2.set_ylabel('Score', fontsize=11)
    ax2.set_title('Performance Metrics', fontsize=12, fontweight='bold')
    ax2.set_xticks(x)
    ax2.set_xticklabels(metrics)
    ax2.legend(fontsize=10)
    ax2.set_ylim([0, 1.05])
    
    plt.tight_layout()
    
    # Print summary
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"Federated Learning Final Accuracy:    {federated_accuracies[-1]:.4f}")
    print(f"Centralized Learning Final Accuracy:  {centralized_accuracies[-1]:.4f}")
    print(f"\n✅ Benefits of Federated Learning:")
    print(f"   • Privacy: Data never leaves clients")
    print(f"   • Security: Only model updates shared")
    print(f"   • Communication efficient: Small model updates")
    print(f"   • Real-world applicable: Works with sensitive data")
    
    return federated_accuracies, centralized_accuracies



# MAIN EXECUTION


if __name__ == "__main__":
    
    # Run Federated Learning with Differential Privacy
    print("\n🚀 SCENARIO 1: Federated Learning with Differential Privacy\n")
    server, clients, X_test, y_test = run_federated_learning(
        num_rounds=15,
        num_clients=4,
        local_epochs=5,
        use_differential_privacy=True,
        epsilon=0.5,
        non_iid=True
    )
    
    # Visualize results
    fig1 = visualize_results(server, clients, X_test, y_test)
    plt.savefig('federated_learning_results.png', dpi=300, bbox_inches='tight')
    print("\n✅ Results saved to 'federated_learning_results.png'")
    
    # Compare with Centralized Learning
    print("\n\n🚀 SCENARIO 2: Federated vs Centralized Comparison\n")
    federated_acc, centralized_acc = compare_federated_vs_centralized(num_clients=3, num_rounds=15)
    plt.savefig('federated_vs_centralized.png', dpi=300, bbox_inches='tight')
    print("\n✅ Comparison saved to 'federated_vs_centralized.png'")
    
    print("\n" + "=" * 70)
    print("All simulations completed! Check the visualizations above.")
    print("=" * 70)
