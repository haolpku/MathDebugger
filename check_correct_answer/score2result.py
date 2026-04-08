import json
import argparse


def read_json(file_path):
    with open(file_path, 'r', encoding='utf-8') as f:
        return json.load(f)


def add_result(data, threshold=0.5):
    for entry in data:
        if 'score' in entry:
            entry['result'] = 'correct' if entry['score'] > threshold else 'incorrect'
        else:
            entry['result'] = 'unknown'
    return data


def save_as_json(data, output_path):
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=4)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert PRM scores to correct/incorrect results")
    parser.add_argument("--input", required=True, help="Input JSON file with scores")
    parser.add_argument("--output", required=True, help="Output JSON file with results")
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()

    data = read_json(args.input)
    updated_data = add_result(data, args.threshold)
    save_as_json(updated_data, args.output)
    print(f"Processed {len(data)} entries → {args.output}")
