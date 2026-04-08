import json
import argparse
from sklearn.metrics import accuracy_score, f1_score

parser = argparse.ArgumentParser(description="Evaluate question correctness detection")
parser.add_argument("--labels", default="check_correct_question/data/math.json")
parser.add_argument("--predictions", default="check_correct_question/output/cot_math_GPT_deepseek-reasoner.json")
args = parser.parse_args()

label_mapping = {
    "correct": 1,
    "expression_error": 0,
    "lack_of_conditions": 0,
    "contradictions": 0,
    "unrealistic": 0
}

predict_mapping = {
    "correct": 1,
    "incorrect": 0
}

with open(args.predictions, "r", encoding="utf-8") as file:
    predict = json.load(file)

with open(args.labels, "r", encoding="utf-8") as file:
    label = json.load(file)

predict_list = []
label_list = []

for i in range(len(predict)):
    predict_list.append(predict_mapping[predict[i]['result']])
    label_list.append(label_mapping[label[i]['type']])

assert len(predict_list) == len(label_list), "Predictions and labels length mismatch!"

accuracy = accuracy_score(label_list, predict_list)
f1 = f1_score(label_list, predict_list)

print(f"Total Accuracy: {accuracy:.4f}")
print(f"F1-Score: {f1:.4f}")
