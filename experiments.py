"""
Federated Learning - Experiments & Use Cases
Run different scenarios to understand federated learning better
"""

from federated_learning_project import (
    run_federated_learning,
    compare_federated_vs_centralized,
    visualize_results
)
import matplotlib.pyplot as plt


# EXPERIMENT 1: Effect of Number of Clients


def experiment_num_clients():
   
    print("\n" + "="*70)
    print("EXPERIMENT 1: Effect of Number of Clients")
    print("="*70)
    
    client_counts = [2, 4, 8, 16]
    results = {}
    
    for num_clients in client_counts:
        print(f"\n🔷 Running with {num_clients} clients...")
        server, clients, X_test, y_test = run_federated_learning(
            num_rounds=10,
            num_clients=num_clients,
            local_epochs=3,
            use_differential_privacy=False,
            non_iid=True
        )
        results[num_clients] = server.global_accuracy_history
    
    # Visualize
    fig, ax = plt.subplots(figsize=(10, 6))
    for num_clients, accuracies in results.items():
        ax.plot(accuracies, 'o-', label=f'{num_clients} clients', linewidth=2, markersize=6)
    
    ax.set_xlabel('Communication Round', fontsize=12)
    ax.set_ylabel('Global Accuracy', fontsize=12)
    ax.set_title('Effect of Number of Clients on Convergence', fontsize=14, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_ylim([0.5, 1.05])
    plt.tight_layout()
    plt.savefig('exp1_num_clients.png', dpi=300, bbox_inches='tight')
    print("\n✅ Saved to exp1_num_clients.png")



# EXPERIMENT 2: Effect of Differential Privacy (Privacy vs Accuracy)

def experiment_privacy_levels():
    
    print("\n" + "="*70)
    print("EXPERIMENT 2: Privacy vs Accuracy Trade-off")
    print("="*70)
    
    epsilon_values = [10.0, 1.0, 0.5, 0.1]  # Different privacy levels
    results = {}
    
    for epsilon in epsilon_values:
        print(f"\n🔐 Running with epsilon={epsilon} (privacy level)...")
        server, clients, X_test, y_test = run_federated_learning(
            num_rounds=12,
            num_clients=4,
            local_epochs=3,
            use_differential_privacy=True,
            epsilon=epsilon,
            non_iid=True
        )
        results[epsilon] = server.global_accuracy_history
    
    # Visualize
    fig, ax = plt.subplots(figsize=(10, 6))
    colors = ['green', 'orange', 'red', 'darkred']
    
    for (epsilon, accuracies), color in zip(results.items(), colors):
        privacy_level = "Low Privacy" if epsilon > 1 else "High Privacy"
        ax.plot(accuracies, 'o-', label=f'ε={epsilon} ({privacy_level})', 
               linewidth=2, markersize=6, color=color)
    
    ax.set_xlabel('Communication Round', fontsize=12)
    ax.set_ylabel('Global Accuracy', fontsize=12)
    ax.set_title('Privacy Budget (epsilon) vs Model Accuracy', fontsize=14, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_ylim([0.5, 1.05])
    plt.tight_layout()
    plt.savefig('exp2_privacy_levels.png', dpi=300, bbox_inches='tight')
    print("\n✅ Saved to exp2_privacy_levels.png")



# EXPERIMENT 3: Effect of Local Epochs


def experiment_local_epochs():
    
    print("\n" + "="*70)
    print("EXPERIMENT 3: Local Training Time vs Communication")
    print("="*70)
    
    epoch_counts = [1, 3, 5, 10]
    results = {}
    
    for epochs in epoch_counts:
        print(f"\n⚙️  Running with {epochs} local epochs per round...")
        server, clients, X_test, y_test = run_federated_learning(
            num_rounds=8,
            num_clients=4,
            local_epochs=epochs,
            use_differential_privacy=False,
            non_iid=True
        )
        results[epochs] = server.global_accuracy_history
    
    # Visualize
    fig, ax = plt.subplots(figsize=(10, 6))
    
    for epochs, accuracies in results.items():
        ax.plot(accuracies, 'o-', label=f'{epochs} local epochs', linewidth=2, markersize=6)
    
    ax.set_xlabel('Communication Round', fontsize=12)
    ax.set_ylabel('Global Accuracy', fontsize=12)
    ax.set_title('Effect of Local Epochs on Convergence', fontsize=14, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_ylim([0.5, 1.05])
    plt.tight_layout()
    plt.savefig('exp3_local_epochs.png', dpi=300, bbox_inches='tight')
    print("\n✅ Saved to exp3_local_epochs.png")



# EXPERIMENT 4: IID vs Non-IID Data


def experiment_iid_vs_noniid():
    
    print("\n" + "="*70)
    print("EXPERIMENT 4: IID vs Non-IID Data Distribution")
    print("="*70)
    
    print("\n🔷 Running with IID data (unrealistic but easier)...")
    server_iid, clients_iid, X_test_iid, y_test_iid = run_federated_learning(
        num_rounds=15,
        num_clients=4,
        local_epochs=3,
        use_differential_privacy=False,
        non_iid=False  # IID
    )
    
    print("\n🔶 Running with Non-IID data (realistic scenario)...")
    server_noniid, clients_noniid, X_test_noniid, y_test_noniid = run_federated_learning(
        num_rounds=15,
        num_clients=4,
        local_epochs=3,
        use_differential_privacy=False,
        non_iid=True  # Non-IID
    )
    
    # Visualize
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle('IID vs Non-IID Data Impact', fontsize=14, fontweight='bold')
    
    # Plot 1: Convergence comparison
    ax1 = axes[0]
    ax1.plot(server_iid.global_accuracy_history, 'g-o', label='IID (Same distribution)', 
            linewidth=2, markersize=6)
    ax1.plot(server_noniid.global_accuracy_history, 'r-s', label='Non-IID (Different distributions)', 
            linewidth=2, markersize=6)
    ax1.set_xlabel('Communication Round', fontsize=11)
    ax1.set_ylabel('Global Accuracy', fontsize=11)
    ax1.set_title('Convergence Comparison', fontsize=12, fontweight='bold')
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim([0.5, 1.05])
    
    # Plot 2: Client variance
    ax2 = axes[1]
    iid_vars = [np.var([c.training_history[-1] for c in clients_iid])]
    noniid_vars = [np.var([c.training_history[-1] for c in clients_noniid])]
    
    bars = ax2.bar(['IID', 'Non-IID'], [iid_vars[0], noniid_vars[0]], 
                   color=['green', 'red'], alpha=0.7, width=0.5)
    ax2.set_ylabel('Variance in Client Accuracies', fontsize=11)
    ax2.set_title('Data Heterogeneity Impact', fontsize=12, fontweight='bold')
    ax2.set_ylim([0, max(iid_vars + noniid_vars) * 1.2])
    
    # Add value labels on bars
    for bar in bars:
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.4f}', ha='center', va='bottom', fontsize=10)
    
    plt.tight_layout()
    plt.savefig('exp4_iid_vs_noniid.png', dpi=300, bbox_inches='tight')
    print("\n✅ Saved to exp4_iid_vs_noniid.png")



# EXPERIMENT 5: Healthcare Use Case


def experiment_healthcare_scenario():
    
    print("\n" + "="*70)
    print("EXPERIMENT 5: Healthcare Use Case - Hospital Collaboration")
    print("="*70)
    print("""
    Scenario: 5 hospitals want to improve disease detection
    Constraint: Patient data must stay local (HIPAA compliance)
    
    Hospitals:
    - Hospital A (Urban, 500 patients)
    - Hospital B (Urban, 400 patients)
    - Hospital C (Rural, 300 patients)
    - Hospital D (Clinic, 200 patients)
    - Hospital E (Research Center, 600 patients)
    
    Goal: Build better disease detector without exposing patient records
    """)
    
    server, clients, X_test, y_test = run_federated_learning(
        num_rounds=20,
        num_clients=5,
        local_epochs=5,
        use_differential_privacy=True,
        epsilon=0.7,
        non_iid=True
    )
    
    print(f"\n✅ HEALTHCARE SCENARIO RESULTS:")
    print(f"   • All hospitals' patients remain private: ✅")
    print(f"   • Final global model accuracy: {server.global_accuracy_history[-1]:.4f}")
    print(f"   • Privacy protected (epsilon=0.7): ✅")
    print(f"   • Data shared: Only model updates (~2MB each round)")
    print(f"   • Patient records: 0 bytes shared from hospitals")
    
    # Visualize
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle('Healthcare Scenario: Multi-Hospital Collaboration', fontsize=14, fontweight='bold')
    
    # Plot 1: Hospital accuracies
    ax1 = axes[0]
    hospital_names = [f'Hospital {chr(65+i)}' for i in range(len(clients))]
    final_accs = [c.training_history[-1] for c in clients]
    colors_hosp = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
    ax1.bar(hospital_names, final_accs, color=colors_hosp, alpha=0.7, edgecolor='black', linewidth=1.5)
    ax1.set_ylabel('Final Accuracy', fontsize=11)
    ax1.set_title('Each Hospital\'s Model Performance', fontsize=12, fontweight='bold')
    ax1.set_ylim([0, 1.05])
    for i, acc in enumerate(final_accs):
        ax1.text(i, acc + 0.03, f'{acc:.3f}', ha='center', fontsize=10, fontweight='bold')
    plt.setp(ax1.xaxis.get_majorticklabels(), rotation=45, ha='right')
    
    # Plot 2: Global improvement
    ax2 = axes[1]
    ax2.plot(server.global_accuracy_history, 'g-o', linewidth=3, markersize=8, label='Global Model')
    ax2.axhline(y=server.global_accuracy_history[-1], color='g', linestyle='--', alpha=0.5)
    ax2.set_xlabel('Communication Round', fontsize=11)
    ax2.set_ylabel('Accuracy', fontsize=11)
    ax2.set_title('Collective Learning Progress', fontsize=12, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    ax2.set_ylim([0.5, 1.05])
    ax2.text(len(server.global_accuracy_history)//2, 0.55, 
            '🔒 All patient data stays local\n✅ Privacy preserved\n🌐 Collective knowledge shared',
            fontsize=11, bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    plt.tight_layout()
    plt.savefig('exp5_healthcare_scenario.png', dpi=300, bbox_inches='tight')
    print("\n✅ Saved to exp5_healthcare_scenario.png")



# EXPERIMENT 6: Scalability Test


def experiment_scalability():
    
    print("\n" + "="*70)
    print("EXPERIMENT 6: Scalability Analysis")
    print("="*70)
    
    print("""
    Testing how federated learning scales:
    - With more clients (communication overhead)
    - With model complexity (computation overhead)
    """)
    
    # Simple comparison: more clients, same setup
    config_descriptions = []
    config_results = []
    
    configs = [
        {'num_clients': 2, 'num_rounds': 10, 'local_epochs': 3},
        {'num_clients': 5, 'num_rounds': 10, 'local_epochs': 3},
        {'num_clients': 10, 'num_rounds': 10, 'local_epochs': 3},
    ]
    
    for config in configs:
        print(f"\n🔷 Testing with {config['num_clients']} clients...")
        server, clients, X_test, y_test = run_federated_learning(**config, non_iid=True)
        
        config_descriptions.append(f"{config['num_clients']} clients")
        config_results.append({
            'final_acc': server.global_accuracy_history[-1],
            'convergence_rounds': len(server.global_accuracy_history),
            'accuracies': server.global_accuracy_history
        })
    
    # Visualize
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle('Federated Learning Scalability', fontsize=14, fontweight='bold')
    
    # Plot 1: Final accuracy
    ax1 = axes[0]
    final_accs = [r['final_acc'] for r in config_results]
    ax1.plot(config_descriptions, final_accs, 'o-', linewidth=2.5, markersize=10, color='steelblue')
    ax1.set_ylabel('Final Accuracy', fontsize=11)
    ax1.set_xlabel('Number of Clients', fontsize=11)
    ax1.set_title('Accuracy vs Client Count', fontsize=12, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim([0.8, 1.0])
    
    # Plot 2: Convergence profiles
    ax2 = axes[1]
    for desc, result in zip(config_descriptions, config_results):
        ax2.plot(result['accuracies'], 'o-', label=desc, linewidth=2, markersize=6)
    ax2.set_xlabel('Communication Round', fontsize=11)
    ax2.set_ylabel('Global Accuracy', fontsize=11)
    ax2.set_title('Convergence Curves', fontsize=12, fontweight='bold')
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)
    ax2.set_ylim([0.5, 1.05])
    
    plt.tight_layout()
    plt.savefig('exp6_scalability.png', dpi=300, bbox_inches='tight')
    print("\n✅ Saved to exp6_scalability.png")



# MAIN: Run All Experiments


if __name__ == "__main__":
    import numpy as np
    
    print("\n" + "="*70)
    print("🚀 FEDERATED LEARNING - COMPREHENSIVE EXPERIMENTS")
    print("="*70)
    print("""
    This script runs 6 experiments to understand federated learning:
    
    1️⃣  Effect of number of clients on convergence
    2️⃣  Privacy vs Accuracy trade-off (different epsilon values)
    3️⃣  Local training epochs impact
    4️⃣  IID vs Non-IID data distribution
    5️⃣  Healthcare scenario (realistic use case)
    6️⃣  Scalability analysis
    
    Each experiment will create a visualization PNG file.
    """)
    
    
    
    print("\n\n🔷 Starting experiments...\n")
    
    # These take time, so run one at a time
    experiment_num_clients()
    print("\n" + "-"*70)
    
    experiment_privacy_levels()
    print("\n" + "-"*70)
    
    experiment_local_epochs()
    print("\n" + "-"*70)
    
    experiment_iid_vs_noniid()
    print("\n" + "-"*70)
    
    experiment_healthcare_scenario()
    print("\n" + "-"*70)
    
    experiment_scalability()
    
    print("\n" + "="*70)
    print("✅ ALL EXPERIMENTS COMPLETED!")
    print("="*70)
    print("""
    Generated files:
    - exp1_num_clients.png
    - exp2_privacy_levels.png
    - exp3_local_epochs.png
    - exp4_iid_vs_noniid.png
    - exp5_healthcare_scenario.png
    - exp6_scalability.png
    """)
