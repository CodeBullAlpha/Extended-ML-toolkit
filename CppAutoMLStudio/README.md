# CppAutoMLStudio
A Windows desktop app for machine learning on CSV files, written in C++20 with Qt 6. Load data, prepare it, train and compare
models, search for a good one automatically, or write your own in C++. Nothing needs Python.

## Setup
1. Extract to a simple path, e.g. `C:\Projects\CppAutoMLStudio`.
2. Double-click `setup.bat`. It installs MSYS2 (via winget), GCC, CMake, Ninja and Qt 6, builds the app and runs the tests. It needs internet.
3. Double-click `run.bat`.

If winget is missing, install MSYS2 to `C:\msys64` yourself and run `setup.bat` again.

## Quick start
1. Optional: **Project folder...** (an empty folder starts a new project).
2. **Open CSV** (`examples\scores.csv` or `examples\passed.csv`). The first row must be headers. Quoted commas are not supported.
3. Choose the target and features, then **Train** or **AutoML**. Classification targets must be 0 or 1.

## Data preparation
Look at your data first: **Column stats** shows missing values, ranges and duplicate rows; clicking a column header shows a histogram.

| Option | What it does |
|---|---|
| Missing values | Drop the row, or fill numbers with the mean or median. Text is encoded as all zeros. |
| Encoding | Text columns with 2 to 20 values are one-hot encoded; others are skipped and reported. |
| Scale | Standard (mean, deviation), min-max, or robust (median, interquartile range). |
| Clip outliers | Limits numbers to 1.5 interquartile ranges beyond the quartiles. |
| Remove duplicates | Removes exact repeated rows before splitting. |
| Balance classes | Repeats minority-class training rows. |
| Drop correlated | Drops a numeric column that is over 0.95 correlated with an earlier one. |
| Top features | Keeps the columns most linearly correlated with the target. |

Constant numeric columns are always dropped. These options cannot judge whether a column gives away the answer: untick such columns yourself.

## Algorithms
- Regression: Linear, Ridge, Lasso, Polynomial (degree 2, no interaction terms), Decision tree.
- Classification: Logistic, Decision tree, KNN, Naive Bayes, Neural network (8 hidden units).
- Clustering: K-means (3 clusters).

**Param** is the penalty (Ridge, Lasso), maximum depth (trees) or neighbours (KNN).

## How it works
1. Rows are shuffled with the seed and split 80% training, 20% test (stratified for 0/1 targets).
2. Fill values, categories, clipping limits, feature choice and scaling are learned from training rows only, to avoid leakage.
3. The model is trained and then scored on the test rows: MAE, RMSE, R2, or accuracy, precision, recall, F1 and confusion counts.
4. **AutoML** grid-searches several algorithms with 5-fold cross-validation inside the training rows, ranks them, then tests the winner once.
   The time budget is checked between candidates. K-means is not included.

If you keep changing settings to improve the test score, that score stops being an honest estimate.

## Models and experiments
**Save model** stores the model with its preparation steps. **Load model and predict** adds a prediction column (first 200 rows shown).
Older model files still load. Open only model files you trust. With a project open, runs are listed on the **Experiments** tab (`project.db`).

## Code Studio
Train a regression or classification model, then edit `MyModel` (`fit` and `predict`) and click **Build and run**. It uses the same prepared split.
After a successful run, **Register as algorithm** adds it to the algorithm list, and to the project's `custom_algorithms` folder if one is open.
Custom models cannot be saved as model files or used by AutoML.

**Warning:** this is not a sandbox. Your code has your Windows permissions. Read code before running it, including code from a project someone sent you.

## AI Assistant (optional)
Pick Anthropic or an OpenAI-compatible endpoint, enter your API key and ask. Every send shows the exact text first. It includes column names,
summary statistics and the latest result, not data rows. **Save key** uses Windows Credential Manager. Usage is billed to your key.

## Code layout
`src/engine.*` preparation, algorithms, AutoML and model files; `src/main.cpp` the window; `src/studio*.h` Code Studio;
`src/genai/` the assistant; `src/toolkit/` the original matrix, gradient descent and neural network; `tests/` engine tests.

## Not yet built
Bayesian search, more than two classes, documentation search (RAG), streaming replies, assistant actions, Eigen, logging and packaging.

## Interface
Dark theme. Hover over any button, drop-down or number box to see what it does.

## Network Builder, CNN, GCN and reinforcement learning
Add layers in any order (Dense, Conv 3x3, Max pool, GCN, ReLU, Leaky ReLU, Sigmoid, Tanh), then choose a Softmax or KNN output.
It handles 2 to 50 classes; the target may be text. Input size comes from the ticked numeric features, and the output layer is added for you.
- CNN: each row must be a square greyscale image stored as pixel columns (e.g. 28 x 28 = 784). Image files cannot be loaded yet.
- GCN: rows are linked to their 5 most similar rows. Test-row features (not labels) are part of that graph.
- KNN output: earlier layers train with softmax, then KNN votes using the learned features.
- Limits: 5000 rows, 1024 features, 12 layers. These networks cannot be saved yet.
- Reinforcement tab: tabular Q-learning on a 5 x 5 grid.
"Convert to numbers" adds a `_code` column for the selected column.
