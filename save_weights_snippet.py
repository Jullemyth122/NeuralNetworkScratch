import json
 
weights_data = {
    "weights_ih": weights_ih,
    "weights_ho": weights_ho,
    "biases_h":   biases_h,
    "biases_o":   biases_o,
    "hidden_nodes": hidden_nodes,
    "output_nodes": output_nodes,
    "input_nodes":  input_nodes,
}
 
with open("weights.json", "w") as f:
    json.dump(weights_data, f)
 
print("\n✅  Weights saved to weights.json — run custom_tester.py to draw digits!")
 
