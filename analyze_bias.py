import os
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from model import AgeCNN, UTKFaceDataset, get_transform


def main():
    # Device setup
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    script_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(script_dir, "crop_part1")
    model_path = os.path.join(script_dir, "best_age_cnn.pth")

    # Load model
    model = AgeCNN().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    # Prepare dataset
    transform = get_transform()
    dataset = UTKFaceDataset(data_dir, transform=transform)

    # Inference with metadata
    true_ages, pred_ages, races, genders = [], [], [], []
    with torch.no_grad():
        for fname, (img, true_age) in zip(dataset.files, dataset):
            # parse filename
            base = os.path.splitext(fname)[0]
            parts = base.split('_')
            if len(parts) < 3:  # ensure age_gender_race
                continue
            _, gender_lbl, race_lbl = parts[:3]
            if not (gender_lbl.isdigit() and race_lbl.isdigit()):
                continue
            gender = int(gender_lbl)
            race = int(race_lbl)

            # predict
            x = img.unsqueeze(0).to(device)
            pred = model(x).item()

            # record
            true_ages.append(true_age.item())
            pred_ages.append(pred)
            genders.append(gender)
            races.append(race)

    # Build DataFrame
    df = pd.DataFrame({
        'true_age': true_ages,
        'pred_age': pred_ages,
        'gender': genders,
        'race': races
    })
    df['abs_error'] = np.abs(df['true_age'] - df['pred_age'])

    # Define age groups
    age_bins = [0, 18, 35, 55, 80, 116]
    age_labels = ['0-18','19-35','36-55','56-80','81+']
    df['age_group'] = pd.cut(df['true_age'], bins=age_bins, labels=age_labels, include_lowest=True)

    # Heatmap: Age x Race
    pivot_race = df.pivot_table(index='age_group', columns='race', values='abs_error', aggfunc='mean')
    plt.figure(figsize=(8,6))
    sns.heatmap(pivot_race, annot=True, fmt='.2f', cmap='viridis')
    plt.title('MAE by Age Group and Race')
    plt.ylabel('Age Group')
    plt.xlabel('Race')
    plt.tight_layout()
    out_race = os.path.join(script_dir, 'heatmap_age_race.png')
    plt.savefig(out_race)
    plt.show()
    print(f"Saved heatmap: {out_race}")

    # Heatmap: Age x Gender
    pivot_gender = df.pivot_table(index='age_group', columns='gender', values='abs_error', aggfunc='mean')
    plt.figure(figsize=(8,6))
    sns.heatmap(pivot_gender, annot=True, fmt='.2f', cmap='magma')
    plt.title('MAE by Age Group and Gender')
    plt.ylabel('Age Group')
    plt.xlabel('Gender')
    plt.tight_layout()
    out_gender = os.path.join(script_dir, 'heatmap_age_gender.png')
    plt.savefig(out_gender)
    plt.show()
    print(f"Saved heatmap: {out_gender}")

    # Error distribution by age group (violin plot)
    plt.figure(figsize=(8,5))
    sns.violinplot(x='age_group', y='abs_error', data=df, inner='quartile', palette='pastel')
    plt.title('Error Distribution by Age Group')
    plt.xlabel('Age Group')
    plt.ylabel('Absolute Error (years)')
    plt.tight_layout()
    out_violin = os.path.join(script_dir, 'error_distribution_by_age.png')
    plt.savefig(out_violin)
    plt.show()
    print(f"Saved error distribution plot: {out_violin}")

 # Build a DataFrame of per‐age‐group metrics
    group_stats = df.groupby('age_group')['abs_error'] \
                    .agg(MAE='mean', N_images='count') \
                    .reset_index()

    # Compute Pearson correlation
    corr = group_stats['MAE'].corr(group_stats['N_images'])
    print(f"\nCorrelation between MAE and sample count: {corr:.2f}")

    # Plot
    plt.figure(figsize=(6,4))
    plt.scatter(group_stats['N_images'], group_stats['MAE'], s=100)
    for _, row in group_stats.iterrows():
        plt.text(row['N_images']+5, row['MAE'], row['age_group'],
                 verticalalignment='center')
    plt.xlabel("Number of Images in Age Group")
    plt.ylabel("Mean Absolute Error (years)")
    plt.title("MAE vs. Sample Count by Age Group")
    plt.tight_layout()
    out_scatter = os.path.join(script_dir, 'mae_vs_count_scatter.png')
    plt.savefig(out_scatter)
    plt.show()
    print(f"Saved scatter plot: {out_scatter}")


if __name__ == '__main__':
    main()




