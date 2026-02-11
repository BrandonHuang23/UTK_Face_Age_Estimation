# UTKFace Age Estimation CNN

A PyTorch CNN that predicts a person's age from a face image, trained on the [UTKFace dataset](https://susanqq.github.io/UTKFace/). Includes bias analysis across age, race, and gender groups.

## Architecture

3-layer CNN (Conv → ReLU → MaxPool) with a fully connected regressor head. Input: 200x200 RGB face images. Output: predicted age (regression).

## Results

**Best validation MAE: ~5.2 years** (80/20 train/val split, 30 epochs, Adam optimizer with StepLR scheduler)

| Age Group | MAE (years) | Samples |
|-----------|-------------|---------|
| 0–18      | 3.15        | 4,106   |
| 19–35     | 5.22        | 2,176   |
| 36–55     | 6.58        | 1,699   |
| 56–80     | 8.34        | 1,453   |
| 81+       | 10.57       | 346     |

### Error Distribution by Age Group
![Error distribution](error_distribution_by_age.png)

### Bias Analysis
![MAE by age and race](heatmap_age_race.png)
![MAE by age and gender](heatmap_age_gender.png)

### MAE vs. Sample Count
![MAE vs count](mae_vs_count_scatter.png)

## Usage

**Setup:**
```bash
pip install torch torchvision pillow pandas matplotlib seaborn numpy
```

**Dataset:** Download `crop_part1` from the [UTKFace dataset](https://susanqq.github.io/UTKFace/) and place it in the project root.

**Train:**
```bash
python train.py
```

**Inference** (on new images in a `new_faces/` folder):
```bash
python infer.py
```

**Bias analysis:**
```bash
python analyze_bias.py
```

## Project Structure

```
model.py          # Dataset class and CNN architecture
train.py          # Training loop with checkpointing
infer.py          # Run predictions on new images
analyze_bias.py   # Bias/fairness analysis with visualizations
```
