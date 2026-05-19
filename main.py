#!/usr/bin/env python3
"""Perceptron (Pocket PLA) trainer and evaluator.

Usage:
  python perceptron.py --train digits.train --test digits.test --target 0

This script trains a pocket perceptron to separate a chosen target digit
from the others using the two provided features. It prints in-sample and
out-of-sample errors and saves a decision-boundary plot `boundary.png`.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt


def load_dataset(path):
    data = np.loadtxt(path)
    if data.ndim == 1:
        data = data.reshape(1, -1)
    labels = data[:, 0].astype(int)
    X = data[:, 1:]
    return X, labels


def to_binary(labels, target):
    return np.where(labels == target, 1, -1)


def add_bias(X):
    return np.hstack([np.ones((X.shape[0], 1)), X])


def pocket_pla(X, y, max_epochs=100, lr=1.0, max_updates=10000, rng=None):
    if rng is None:
        rng = np.random.default_rng(0)
    N, d = X.shape
    w = np.zeros(d)
    pocket_w = w.copy()
    best_acc = 0.0
    updates = 0

    for epoch in range(max_epochs):
        # shuffle indices
        idx = rng.permutation(N)
        any_mis = False
        for i in idx:
            if updates >= max_updates:
                return pocket_w
            xi = X[i]
            yi = y[i]
            if np.sign(w.dot(xi)) != np.sign(yi) and yi != 0:
                w = w + lr * yi * xi
                updates += 1
                any_mis = True
                # evaluate
                preds = np.sign(X.dot(w))
                acc = np.mean(preds == np.sign(y))
                if acc > best_acc:
                    best_acc = acc
                    pocket_w = w.copy()
        if not any_mis:
            # perfectly separated
            pocket_w = w.copy()
            break
    return pocket_w


def error_rate(w, X, y):
    preds = np.sign(X.dot(w))
    return np.mean(preds != np.sign(y))


def plot_boundary(w, X, y, out_path="boundary.png", target_label=1):
    # Only for 2D features (excluding bias)
    if X.shape[1] != 3:
        return
    # remove bias for plotting grid
    xx = X[:, 1]
    yy = X[:, 2]
    xmin, xmax = xx.min() - 0.1 * abs(xx.max() - xx.min()), xx.max() + 0.1 * abs(xx.max() - xx.min())
    ymin, ymax = yy.min() - 0.1 * abs(yy.max() - yy.min()), yy.max() + 0.1 * abs(yy.max() - yy.min())
    xxg, yyg = np.meshgrid(np.linspace(xmin, xmax, 400), np.linspace(ymin, ymax, 400))
    grid = np.c_[np.ones(xxg.ravel().shape), xxg.ravel(), yyg.ravel()]
    vals = grid.dot(w).reshape(xxg.shape)

    plt.figure(figsize=(7, 6))
    plt.contour(xxg, yyg, vals, levels=[0], colors=["k"], linewidths=2)
    # scatter
    pos = y == target_label
    neg = ~pos
    plt.scatter(xx[pos], yy[pos], c="C0", label="+1", edgecolor="k", s=40)
    plt.scatter(xx[neg], yy[neg], c="C1", label="-1", edgecolor="k", s=40)
    plt.legend()
    plt.xlabel("x1")
    plt.ylabel("x2")
    plt.title("Pocket Perceptron decision boundary")
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", default="digits.train", help="training file path")
    parser.add_argument("--test", default="digits.test", help="test file path")
    parser.add_argument("--target", type=int, default=0, help="target digit to classify as +1")
    parser.add_argument("--epochs", type=int, default=100, help="max epochs")
    parser.add_argument("--lr", type=float, default=1.0, help="learning rate")
    parser.add_argument("--max-updates", type=int, default=10000, help="max perceptron updates")
    parser.add_argument("--out", default="boundary.png", help="output plot filename")
    args = parser.parse_args(argv)

    train_p = Path(args.train)
    test_p = Path(args.test)
    if not train_p.exists() or not test_p.exists():
        print("Train or test file not found.")
        sys.exit(1)

    X_train_raw, y_train_raw = load_dataset(train_p)
    X_test_raw, y_test_raw = load_dataset(test_p)

    if X_train_raw.shape[1] != 2:
        print("Expected two features per example for plotting. Found", X_train_raw.shape[1])

    y_train = to_binary(y_train_raw, args.target)
    y_test = to_binary(y_test_raw, args.target)

    X_train = add_bias(X_train_raw)
    X_test = add_bias(X_test_raw)

    w = pocket_pla(X_train, y_train, max_epochs=args.epochs, lr=args.lr, max_updates=args.max_updates)

    ein = error_rate(w, X_train, y_train)
    eout = error_rate(w, X_test, y_test)

    print(f"Target digit = {args.target}")
    print(f"In-sample error (E_in): {ein:.4f}")
    print(f"Out-of-sample error (E_out): {eout:.4f}")

    # Plot decision boundary (works for 2 features)
    try:
        plot_boundary(w, X_test, y_test, out_path=args.out, target_label=1)
        print(f"Saved decision boundary to {args.out}")
    except Exception as exc:
        print("Could not plot decision boundary:", exc)


if __name__ == "__main__":
    main()
