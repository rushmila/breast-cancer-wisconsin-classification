# ---------------------------------------------------------------------------------------------
# Author: Rushmila Islam
# Project: Under the hood: Investigating Model Training Trajectories ("Bad Behavior" Patterns)
# Usage:    python bcw.py --model <model_name>
# Example:  python bcw.py gbm 
# Model names:  nn | sgd | gbm 
# ----------------------------------------------------------------------------------------------

import argparse
import random
import warnings
import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt

from pathlib import Path

from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import SGDClassifier
from xml.parsers.expat import model
from datetime import datetime
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import GradientBoostingClassifier

# ---------------------------------------------------------------------------
# Loding Data
# ---------------------------------------------------------------------------

def read_data(file_path):
    """
    Reads the dataset from the specified file path.

    Parameters:
    - file_path: str, path to the dataset file.

    Returns:
    - df: pandas DataFrame containing the dataset.
    """
    
    try:
        df = pd.read_csv(file_path, header=None)
    except FileNotFoundError:
            print(f"Error: The file {file_path} was not found.")
            exit(1)
    return df

# ---------------------------------------------------------------------------
# Stchastic Gradiant Model
# ---------------------------------------------------------------------------

def sgd(X, y, seeds, iter=200):
  print("SGD Classifier.........")
  X = np.asarray(X)
  y = np.asarray(y)
  trajectory_dfs = []
  accuracies = []
  n_samples = len(X)

  for seed in range(1,seeds+1):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=seed, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    X_scaled = scaler.transform(X)

    sgd_model = SGDClassifier(
        learning_rate= "constant", 
        eta0=0.01,
        loss="log_loss",
        penalty="l2",
        alpha= 0.01, 
        max_iter=1,
        warm_start=True,
        random_state=seed,
        verbose=0
    )

    seed_frames = []
    all_acc = []
    for step in range(1, iter + 1):
      with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        sgd_model.fit(X_train_scaled, y_train)
        acc = sgd_model.score(X_test_scaled, y_test)
        all_acc.append(acc)
        probs_c1 = sgd_model.predict_proba(X_scaled)[:, 1]

      seed_frames.append(
          pd.DataFrame({
              "seed": seed,
              "X_idx": np.arange(n_samples),
              "iteration": step,
              "probability_class_1": probs_c1,
              "label": y,
          })
      )

    mean_acc = np.mean(all_acc)
    print(f"Seed: {seed} | mean test acc for {iter} {mean_acc:.4f}")

    trajectory_dfs.extend(seed_frames)

    acc = sgd_model.score(X_test_scaled, y_test)
    accuracies.append(acc)

  sgd_trajectory_df = pd.concat(trajectory_dfs, ignore_index=True)
  print(f"DataFrame Created! Shape: {sgd_trajectory_df.shape}")
  print(
      f"Mean Test Accuracy: {np.mean(accuracies):.4f} ±"
      f" {np.std(accuracies):.4f}"
  )

  return sgd_model, sgd_trajectory_df

# ---------------------------------------------------------------------------
# Gradiant Boosting Model
# ---------------------------------------------------------------------------

def gbm(X, y, seeds, iter=200):
  print("Gradient Boosting.........")
  X = np.asarray(X)
  y = np.asarray(y)
  
  trajectory_dfs = []
  accuracies = []
  n_samples = len(X)

  for seed in range(1,seeds+1):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=seed, stratify=y
    )

    # No StandardScaler: trees split on thresholds, so scaling changes nothing.
    # warm_start=True: each fit() keeps the existing trees and only adds the new ones.
    gbm_model = GradientBoostingClassifier(
        n_estimators=10,
        learning_rate=0.05,
        max_depth=3,
        subsample=0.8,  
        loss="log_loss", # each tree sees a random 80% of rows -> seeds differ
        warm_start=True,
        random_state=seed,
        verbose=0
    )
    seed_frames = []
    all_acc = []
    for step in range(1, iter + 1):
        gbm_model.set_params(n_estimators=step)   # ask for one more tree than last time
        gbm_model.fit(X_train, y_train)           # fits only that new tree
        acc = gbm_model.score(X_test, y_test)
        # print(f"Step: {step} | Accuracy: {acc}")
        all_acc.append(acc)
        probs_c1 = gbm_model.predict_proba(X)[:, 1]

        seed_frames.append(
            pd.DataFrame({
                "seed": np.int16(seed),
                "X_idx": np.arange(n_samples, dtype=np.int16),
                "iteration": np.int16(step),
                "probability_class_1": probs_c1.astype(np.float32),
                "label": y.astype(np.int8),
            })
        )
    mean_acc = np.mean(all_acc)
    print(f"Seed: {seed} | mean test acc for {iter} {mean_acc:.4f}")

    trajectory_dfs.extend(seed_frames)
    accuracies.append(all_acc[-1])   # accuracy with all trees

  gbm_trajectory_df = pd.concat(trajectory_dfs, ignore_index=True)
  print(f"DataFrame Created! Shape: {gbm_trajectory_df.shape}")
  print(
      f"Mean Test Accuracy: {np.mean(accuracies):.4f} ±"
      f" {np.std(accuracies):.4f}"
  )

  return gbm_model, gbm_trajectory_df

# ---------------------------------------------------------------------------
# Neural Network Model
# ---------------------------------------------------------------------------
def nn(X, y, seeds, iter=200):
    print("Neural Network.........")
    trajectory_dfs = []
    accuracies = []
    n_samples = len(X)
    
    for seed in range(1,seeds+1):
        X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.3, random_state=seed, stratify=y
            )
    
        scaler = StandardScaler()
        scaler.fit_transform(X_train)
        X_scaled = scaler.transform(X)
        X_train_scaled = scaler.transform(X_train)
        X_test_scaled = scaler.transform(X_test)
    
        all_acc = []
        seed_frames = []
        nn_model = MLPClassifier(
                    hidden_layer_sizes=(16,), 
                    learning_rate= "constant",
                    alpha=0.01,
                    warm_start=True, 
                    max_iter=1, 
                    random_state=seed,
                    batch_size=32,
                    solver="adam"
                )
        
        for step in range(1, iter+1):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)  
                nn_model.fit(X_train_scaled, y_train)                 
                acc = nn_model.score(X_test_scaled, y_test)
                all_acc.append(acc)
                probs_c1 = nn_model.predict_proba(X_scaled)[:, 1]
        
            # print(f"iter {step} | test acc {nn_model.score(X_test_scaled, y_test):.4f}")
            seed_frames.append(
                    pd.DataFrame({
                        "seed": seed,
                        "X_idx": np.arange(n_samples),
                        "iteration": step,
                        "probability_class_1": probs_c1,
                        "label": y,
                })
            )
        
        mean_acc = np.mean(all_acc)
        # print(f"Seed: {seed} | iter {step+1} | test acc {lr_model.score(X_test_scaled, y_test):}")
        print(f"Seed: {seed} | mean test acc for {iter} {mean_acc}")
        
        trajectory_dfs.extend(seed_frames)
        
        acc = nn_model.score(X_test_scaled, y_test)
        accuracies.append(acc)
        # print(f"Seed {seed} : Accuracy = {acc:.4f}")
        
    nn_trajectory_df = pd.concat(trajectory_dfs, ignore_index=True)
    print(f"DataFrame Created! Shape: {nn_trajectory_df.shape}")
    print(
          f"Mean Test Accuracy: {np.mean(accuracies):.4f} ±"
          f" {np.std(accuracies):.4f}"
    )
        
    return nn_model, nn_trajectory_df
      
# ---------------------------------------------------------------------------
# Plot trajectory
# ---------------------------------------------------------------------------

def save_observation_trajectory(X_idx, df, actual_y, output_folder='output_obs', model_name='_'):
    """
    Plots the predicted probability trajectory across seeds for a given observation index
    and saves the plot inside the specified output folder.
    """
    os.makedirs(output_folder, exist_ok=True)

    # Filter the dataframe for the specified observation index
    sample_df = df[df['X_idx'] == X_idx]
    actual = actual_y[X_idx]

    plt.figure(figsize=(12, 6))

    # Group by seed and plot the trajectory for each seed
    for seed, group in sample_df.groupby('seed'):
        group_sorted = group.sort_values('iteration')
        plt.plot(group_sorted['iteration'], group_sorted['probability_class_1'], alpha=0.2, linewidth=0.7)

    plt.title(f'Model: {model_name} | Observation#{X_idx} | Actual Class: {actual}')
    plt.xlabel('Iterations')
    plt.ylabel('Predicted Probability of the observation')
    plt.axhline(y=0.5, color='r', linestyle='--', alpha=0.3)
    plt.xlim(0, 200)
    plt.ylim(-0.15, 1.15)
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()

    # Save plot to output_folder
    save_path = os.path.join(output_folder, f'{model_name.lower()}_obs_{X_idx:03d}.png')
    plt.savefig(save_path, dpi=100, bbox_inches='tight')
    plt.close()

# ---------------------------------------------------------------------------
# Plot Trajectory for model
# ---------------------------------------------------------------------------

def plot_trajectory(trajectory_df, y, model_name):
    n = trajectory_df["X_idx"].nunique()
    output_folder = model_name+"_"+"output"
    step = 1
    indices = range(0, n, step)

    print(f"Saving every {step}th {model_name} plot ({len(indices)} of {n} observations) to '{output_folder}'...")

    for idx in indices:
        save_observation_trajectory(
            idx,
            trajectory_df,
            y,
            output_folder,
            model_name
        )
        print(f"Saving {idx}/{n} observations) to '{output_folder}'...")

    print(
        f"Done! Saved {len(indices)} {model_name} plots to '{output_folder}' folder. "
        f"{datetime.now().astimezone().strftime('%Y-%m-%d %H:%M:%S %Z')}"
    )


def main():
    seeds = 2000
    df = read_data('./data/wdbc.data')
        
    X = df.drop(columns=[0, 1])
    y = df[1].map({'M': 1, 'B': 0})
    
    parser = argparse.ArgumentParser(description="Run model trajectory scripts.")
    parser.add_argument(
        "--model",
        type=str.lower,
        choices=["nn", "sgd", "gbm"],
        default=None,
        help="Model to run ('nn', 'gbm' or 'sgd'). Omit to run all models.",
    )
    args = parser.parse_args()

    # If argument is empty then run all
    model = (args.model or "").strip().lower()

    if model == "nn":
        nn_model, nn_trajectory_df = nn(X, y, seeds, iter=200)
        plot_trajectory(nn_trajectory_df, y, "NN")
        nn_trajectory_df.to_csv("nn_trajectory.csv", index=False)
        
    elif model == "sgd":
        sgd_model, sgd_trajectory_df = sgd(X, y, seeds, iter=200)
        plot_trajectory(sgd_trajectory_df, y, "SGD")
        sgd_trajectory_df.to_csv("sgd_trajectory.csv", index=False)
        
    elif model == "gbm":
        gbm_model, gbm_trajectory_df = gbm(X, y, seeds, iter=200)
        plot_trajectory(gbm_trajectory_df, y, "GBM")
        gbm_trajectory_df.to_csv("gbm_trajectory.csv", index=False)
                
    elif model == "":
        print("Running all models...")
        nn_model, nn_trajectory_df = nn(X, y, seeds, iter=200)
        plot_trajectory(nn_trajectory_df, y, "NN")
        nn_trajectory_df.to_csv("nn_trajectory.csv", index=False)
        
        sgd_model, sgd_trajectory_df = sgd(X, y, seeds, iter=200)
        plot_trajectory(sgd_trajectory_df, y, "SGD")
        sgd_trajectory_df.to_csv("sgd_trajectory.csv", index=False)
        
        gbm_model, gbm_trajectory_df = gbm(X, y, seeds, iter=200)
        plot_trajectory(gbm_trajectory_df, y, "GBM")
        gbm_trajectory_df.to_csv("gbm_trajectory.csv", index=False)
    else:
        raise ValueError(f"Unsupported model: {args.model}")


if __name__ == "__main__":
  main()