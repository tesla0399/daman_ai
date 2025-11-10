#!/usr/bin/env python3
"""
Test a saved SABSP checkpoint on a CSV of Big/Small values.

Usage (PowerShell):
  python test_checkpoint_on_csv.py --model sabsp_model_full_best.pt --data testing.csv --seq-len 90 --max-samples 5000

Outputs:
  - Prints accuracy summary
  - Writes a timestamped CSV with per-step predictions and confidences
"""

import argparse
import os
import time
from datetime import datetime
import pandas as pd

# Local import
from custom_bigsmallmodel import SABSPredictor


def find_bs_column(df: pd.DataFrame) -> str:
    """Try to find the column that contains Big/Small labels."""
    candidates = [
        "Big_Small", "big_small", "bigsmall", "BigSmall", "BS", "Label", "Outcome",
    ]
    # Exact match first
    for c in candidates:
        if c in df.columns:
            return c
    # Fallback: try case-insensitive/space-removed variants
    canon = {"".join(col.lower().split()): col for col in df.columns}
    for c in candidates:
        key = "".join(c.lower().split())
        if key in canon:
            return canon[key]
    # If still not found, pick first string-like column
    for col in df.columns:
        if df[col].dtype == object:
            return col
    # Otherwise, raise
    raise ValueError("Could not find a Big/Small column in the CSV.")


def main():
    parser = argparse.ArgumentParser(description="Test a saved SABSP checkpoint on a CSV")
    parser.add_argument("--model", type=str, default="sabsp_model_validated2.pt", help="Path to checkpoint .pt file")
    parser.add_argument("--data", type=str, default="testing2.csv", help="Path to CSV with Big/Small data")
    parser.add_argument("--seq-len", type=int, default=90, help="Sequence length (context window)")
    parser.add_argument("--max-samples", type=int, default=0, help="Limit number of evaluated steps (0 = no limit)")
    parser.add_argument("--patterns", type=str, default="bigsmall_patterns.json", help="Patterns JSON (for predictor init)")
    args = parser.parse_args()

    # Initialize predictor (device is auto-selected inside)
    predictor = SABSPredictor(patterns_json_path=args.patterns, force_gpu=True)

    # Load model checkpoint
    if not os.path.exists(args.model):
        raise FileNotFoundError(f"Model checkpoint not found: {args.model}")
    ok = predictor.load_model(args.model)
    if not ok:
        raise RuntimeError(f"Failed to load model from: {args.model}")

    # Load data
    if not os.path.exists(args.data):
        raise FileNotFoundError(f"Data file not found: {args.data}")
    df = pd.read_csv(args.data)
    col = find_bs_column(df)
    values = df[col].astype(str).tolist()

    # Slide over the series with a context window and evaluate next-step prediction
    seq_len = args.seq_len
    total = 0
    correct = 0
    rows = []

    start_idx = seq_len
    end_idx = len(values) - 1
    if end_idx <= start_idx:
        raise ValueError("Not enough rows for the requested sequence length.")

    if args.max_samples and args.max_samples > 0:
        end_idx = min(end_idx, start_idx + args.max_samples)

    t0 = time.time()
    for i in range(start_idx, end_idx + 1):
        ctx = values[i - seq_len:i]
        actual = values[i]

        try:
            out = predictor.predict_next(ctx, provide_explanation=False)
            pred = out.get("prediction", None)
            conf = float(out.get("confidence", 0))
        except Exception as e:
            pred = None
            conf = 0.0

        total += 1
        if pred == actual:
            correct += 1
        rows.append({
            "index": i,
            "actual": actual,
            "prediction": pred,
            "confidence": conf,
            "correct": int(pred == actual)
        })

    acc = correct / total if total > 0 else 0.0
    dt = time.time() - t0

    # Save results
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_csv = f"model_test_results_{stamp}.csv"
    pd.DataFrame(rows).to_csv(out_csv, index=False)

    print("=" * 80)
    print("CHECKPOINT EVALUATION SUMMARY")
    print("=" * 80)
    print(f"Model:        {args.model}")
    print(f"Data:         {args.data}")
    print(f"Seq len:      {seq_len}")
    print(f"Samples:      {total}")
    print(f"Accuracy:     {acc:.4f} ({acc*100:.2f}%)")
    print(f"Time:         {dt:.2f}s ({dt/total:.4f}s/step)")
    print(f"Results CSV:  {out_csv}")


if __name__ == "__main__":
    main()


