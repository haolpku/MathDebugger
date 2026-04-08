import json
import argparse
import numpy as np
from sklearn.metrics import accuracy_score, f1_score

parser = argparse.ArgumentParser(description="Evaluate question error type detection")
parser.add_argument("--labels", default="check_type_question/data/math.json")
parser.add_argument("--predictions", default="check_type_question/output/cot_math_GPT_o1-preview.json")
args = parser.parse_args()

np.random.seed(42)

label_mapping = {
    "expression_error": 0,
    "lack_of_conditions": 1,
    "contradictions": 2,
    "unrealistic": 3,
}

valid_classes = list(label_mapping.values())

with open(args.predictions, "r", encoding="utf-8") as file:
    predict = json.load(file)

with open(args.labels, "r", encoding="utf-8") as file:
    label = json.load(file)

predict_list = []
label_list = []

for i in range(len(predict)):
    pred_val = predict[i]['result']
    if pred_val in label_mapping:
        predict_list.append(label_mapping[pred_val])
    else:
        predict_list.append(np.random.choice(valid_classes))
    label_list.append(label_mapping[label[i]['type']])

assert len(predict_list) == len(label_list), "Predictions and labels length mismatch!"

accuracy = accuracy_score(label_list, predict_list)
f1_macro = f1_score(label_list, predict_list, average='macro')

print(f"Total Accuracy: {accuracy:.4f}")
print(f"Macro F1-Score: {f1_macro:.4f}")
