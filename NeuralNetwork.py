import math
import random
import json
import os
from collections import defaultdict

from dataset import dataset

# --- 1. Hyperparameters ---
input_nodes   = 100
hidden_nodes  = 64
output_nodes  = 10
learning_rate = 0.05
epochs        = 3000
momentum      = 0.9

# --- 2. Activation Functions ---
def sigmoid(x):
    if x < -700: return 0.0
    if x >  700: return 1.0
    return 1.0 / (1.0 + math.exp(-x))

def sigmoid_derivative(x):
    s = sigmoid(x)
    return s * (1.0 - s)

# --- 3. Train/Test Split ---
random.seed(42)
buckets = defaultdict(list)
for sample in dataset:
    buckets[sample[1]].append(sample)

train_set, test_set = [], []
for label in sorted(buckets):
    samples = buckets[label][:]
    random.shuffle(samples)
    cut = int(len(samples) * 0.8)
    train_set.extend(samples[:cut])
    test_set.extend(samples[cut:])

print("Training the Neural Network (10x10 grids)...")
print(f"Architecture : {input_nodes} → {hidden_nodes} → {output_nodes}")
print(f"Train samples: {len(train_set)} | Test samples: {len(test_set)}")
print(f"Epochs       : {epochs}\n")

# --- 4. Initialize Weights, Biases & Momentum Velocities ---
random.seed(42)
weights_ih = [[random.uniform(-0.5, 0.5) for _ in range(input_nodes)]  for _ in range(hidden_nodes)]
weights_ho = [[random.uniform(-0.5, 0.5) for _ in range(hidden_nodes)] for _ in range(output_nodes)]
biases_h   = [random.uniform(-0.5, 0.5) for _ in range(hidden_nodes)]
biases_o   = [random.uniform(-0.5, 0.5) for _ in range(output_nodes)]

vel_ih = [[0.0] * input_nodes  for _ in range(hidden_nodes)]
vel_ho = [[0.0] * hidden_nodes for _ in range(output_nodes)]
vel_bh = [0.0] * hidden_nodes
vel_bo = [0.0] * output_nodes

# --- 5. Forward Pass (ONLY computes outputs — no updates here) ---
def forward(inputs):
    # Input → Hidden
    hidden_sums, hidden_outputs = [], []
    for h in range(hidden_nodes):
        total = biases_h[h] + sum(inputs[i] * weights_ih[h][i] for i in range(input_nodes))
        hidden_sums.append(total)
        hidden_outputs.append(sigmoid(total))

    # Hidden → Output
    output_sums, outputs = [], []
    for o in range(output_nodes):
        total = biases_o[o] + sum(hidden_outputs[h] * weights_ho[o][h] for h in range(hidden_nodes))
        output_sums.append(total)
        outputs.append(sigmoid(total))

    return hidden_sums, hidden_outputs, output_sums, outputs

# --- 6. Training Loop ---
for epoch in range(epochs):
    total_loss = 0
    random.shuffle(train_set)

    for inputs, label in train_set:
        hidden_sums, hidden_outputs, output_sums, outputs = forward(inputs)

        target = [1.0 if i == label else 0.0 for i in range(output_nodes)]

        # MSE loss
        total_loss += sum((target[o] - outputs[o]) ** 2 for o in range(output_nodes))

        # Output deltas
        output_deltas = [
            (target[o] - outputs[o]) * sigmoid_derivative(output_sums[o])
            for o in range(output_nodes)
        ]

        # Hidden deltas
        hidden_deltas = [
            sum(output_deltas[o] * weights_ho[o][h] for o in range(output_nodes))
            * sigmoid_derivative(hidden_sums[h])
            for h in range(hidden_nodes)
        ]

        # Update Hidden → Output (with momentum)
        for o in range(output_nodes):
            vel_bo[o] = momentum * vel_bo[o] + learning_rate * output_deltas[o]
            biases_o[o] += vel_bo[o]
            for h in range(hidden_nodes):
                vel_ho[o][h] = momentum * vel_ho[o][h] + learning_rate * output_deltas[o] * hidden_outputs[h]
                weights_ho[o][h] += vel_ho[o][h]

        # Update Input → Hidden (with momentum)
        for h in range(hidden_nodes):
            vel_bh[h] = momentum * vel_bh[h] + learning_rate * hidden_deltas[h]
            biases_h[h] += vel_bh[h]
            for i in range(input_nodes):
                vel_ih[h][i] = momentum * vel_ih[h][i] + learning_rate * hidden_deltas[h] * inputs[i]
                weights_ih[h][i] += vel_ih[h][i]

    if (epoch + 1) % 500 == 0:
        print(f"Epoch {epoch+1}/{epochs} | Train Loss: {total_loss / len(train_set):.4f}")

# --- 7. Evaluation ---
def evaluate(data, label):
    correct = 0
    print(f"\n{'#'*40}")
    print(f"  {label} SET RESULTS")
    print(f"{'#'*40}")

    for inputs, true_label in sorted(data, key=lambda x: x[1]):
        _, _, _, outputs = forward(inputs)
        predicted  = outputs.index(max(outputs))
        confidence = max(outputs) * 100
        status     = "✅ SUCCESS" if predicted == true_label else "❌ FAILED"
        if predicted == true_label:
            correct += 1

        print(f"\n{'='*30}")
        print(f"Actual: {true_label} | Predicted: {predicted} | Confidence: {confidence:.1f}% | {status}")
        print(f"{'='*30}")
        for row in range(10):
            print("".join("██" if inputs[row * 10 + col] == 1 else "  " for col in range(10)))

    pct = (correct / len(data)) * 100
    print(f"\n{'='*30}")
    print(f"{label} Accuracy: {correct}/{len(data)} ({pct:.1f}%)")
    print(f"{'='*30}")
    return correct, len(data)

# --- 8. Results ---
print("\n" + "="*40)
print("  TRAINING SET  (data the model learned from)")
print("="*40)
train_correct, train_total = evaluate(train_set, "TRAIN")

print("\n" + "="*40)
print("  TEST SET  (data the model has NEVER seen)")
print("="*40)
test_correct, test_total = evaluate(test_set, "TEST")

# --- 9. Final Summary ---
print(f"""
{'='*40}
  FINAL SUMMARY
{'='*40}
  Train Accuracy : {train_correct}/{train_total} ({(train_correct/train_total)*100:.1f}%)
  Test  Accuracy : {test_correct}/{test_total}  ({(test_correct/test_total)*100:.1f}%)
  {'⚠️  Overfitting detected!' if (train_correct/train_total) - (test_correct/test_total) > 0.15 else '✅  Train/Test gap is acceptable.'}
{'='*40}
""")

# --- 10. Save Weights ---
weights_data = {
    "weights_ih":   weights_ih,
    "weights_ho":   weights_ho,
    "biases_h":     biases_h,
    "biases_o":     biases_o,
    "hidden_nodes": hidden_nodes,
    "output_nodes": output_nodes,
    "input_nodes":  input_nodes,
}
save_path = os.path.join(os.path.dirname(__file__), "weights.json")
with open(save_path, "w") as f:
    json.dump(weights_data, f)

print(f"✅  Weights saved → {save_path}")
print("    Now run custom_tester.py to draw digits!")