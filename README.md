# ML Playground

**Live app:** [https://rijulbhardwaj-machine-learning-streamlit-app-ccr-89469e2-4eumrw.streamlit.app/](https://rijulbhardwaj-machine-learning-streamlit-app-ccr-89469e2-4eumrw.streamlit.app/)

[![ci](https://github.com/RijulBhardwaj/machine-learning/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/RijulBhardwaj/machine-learning/actions/workflows/ci.yml)
[![Deploy to Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://share.streamlit.io/deploy?repository=RijulBhardwaj/machine-learning&branch=main&mainModule=streamlit_app.py)

An interactive Streamlit teaching tool for seeing how classic machine-learning algorithms behave. It grew out of a
set of small, standalone scripts (KNN, SVM, linear regression, k-means, ...) that used toy hand-typed data and
had several bugs; they are now clean, tested functions behind one app.

**For:** students and teachers who want to change a hyperparameter and immediately watch the metrics and plots move.

## Screenshots

<img src="docs/screenshots/home.png" width="49%" alt="Home">
<img src="docs/screenshots/supervised.png" width="49%" alt="Supervised learning page">
<img src="docs/screenshots/compare.png" width="49%" alt="Compare models">
<img src="docs/screenshots/lab.png" width="49%" alt="Bias-variance lab">

## Quick start

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
python -m pytest -q
```

Python 3.13. Or deploy it in one tap with the button above.

## Features

- **Supervised page**: pick a task, a built-in dataset, a model and its hyperparameters. Shows train and test metrics
  (accuracy for classification; R2/RMSE/MAE for regression), a confusion matrix or residual plots, 2D decision regions
  (PCA to 2 components when there are more than 2 features) and a 5-fold learning curve.
- **Unsupervised page**: clustering with silhouette score and adjusted Rand index, a 2D cluster plot (PCA when needed),
  K-Means elbow and silhouette sweep over k, and PCA explained variance.
- **Compare models page**: 5-fold (adjustable) cross-validation table for every model on a dataset.
- **Step-through page**: replay gradient descent on its loss surface, k-means iterations and EM steps with a slider.
- **Bias-variance lab**: polynomial degree (default: n=40 noisy sin(x) sample, degrees 1-12), tree depth or k slider with train vs 5-fold CV curves and a checkpoint question.
- **Hyperparameter search**: grid vs random search on an RBF SVM (C, gamma) over a CV-accuracy heatmap, with best-so-far curves.
- **Checkpoint questions**: pages end with questions that give instant feedback.
- **Explain model**: permutation importance (held-out split) and partial dependence.
- **PCA / LDA page**: from-scratch NumPy implementations (`mlplay/decomp.py`) compared live with scikit-learn.
- **Upload your own CSV** on the Supervised page (numeric features, 10 MB cap).
- All built-in data is generated or bundled by scikit-learn (iris, wine, breast_cancer, diabetes, make_moons, make_blobs, a synthetic cubic curve). Nothing is downloaded.

## Algorithm index

| Algorithm | Where | Original script |
|---|---|---|
| K-Nearest Neighbours | `mlplay/supervised.py` | Supervised/Classification/KNN.py |
| Logistic Regression | `mlplay/supervised.py` | .../Logistic Regression.py |
| Gaussian Naive Bayes | `mlplay/supervised.py` | .../Naive - Bayes.py |
| SVM (linear / RBF / poly) | `mlplay/supervised.py` | .../SVM.py |
| Decision Tree (clf + regressor) | `mlplay/supervised.py` | .../Trees.py |
| Linear Regression, gradient descent (from scratch) | `mlplay/scratch.py: LinearRegressionGD` | .../Linear Regression.py |
| Polynomial Regression, gradient descent (from scratch) | `PolynomialFeatures` + `LinearRegressionGD` | .../Polynomial Regression.py |
| Ridge, closed form (from scratch) | `mlplay/scratch.py: RidgeClosedForm` | .../Ridge Regression |
| K-Means (from scratch) | `mlplay/scratch.py: kmeans` | .../K - Means Clustering.py |
| Gaussian Mixture via EM (from scratch) | `mlplay/scratch.py: gmm_em` | .../Gaussian Mixture.py |
| Agglomerative, DBSCAN, sklearn K-Means / GMM | `mlplay/unsupervised.py` | new |
| PCA (from scratch, SVD) and LDA (from scratch, Fisher) | `mlplay/decomp.py` | the PCA/LDA files were empty (Isomap/AutoEncoder still not implemented) |

The original scripts were removed (their logic lives in `mlplay/`). Sklearn counterparts of each scratch algorithm are
selectable in the app so you can compare them side by side.

## Bugs fixed from the originals
- Linear/polynomial GD: unscaled targets with a fixed learning rate never converged; now standardised internally, with the
  learning rate capped at 1/lambda_max so it cannot diverge.
- Ridge: explicit matrix inverse replaced by `solve`.
- K-Means: seeded with the first k points, silently dropped empty clusters, compared lists for convergence. Now k-means++ with restarts and empty-cluster re-seeding.
- GMM: means initialised in [0,1] for data near 150 (zero densities, NaNs), no regularisation, no convergence test, no likelihood. Now log-space, k-means init, covariance regularisation.
- Classification scripts used 8-10 hand-typed points and plotted/fitted on the full set; now evaluated on proper datasets with a stratified hold-out split.

## How it works and what the numbers mean
- Hold-out metrics: stratified (classification) 75/25 split by default, seed 0; train and test are labelled separately.
- Learning curve and compare table: 5-fold cross-validation (shuffled, seed 0); the table shows mean and standard deviation of the fold scores with default hyperparameters. These are estimates on small datasets and vary with the seed.
- The decision-region plot for datasets with more than 2 features refits the model on 2 PCA components, so it will not match the full-feature accuracy.
- Clustering: features standardised; ground-truth labels are used only to compute adjusted Rand index after the fact.
- Scratch implementations are checked against scikit-learn in `tests/test_scratch.py` (coefficients, inertia, partition agreement, log-likelihood).

## Limitations
- Small, clean teaching datasets only; no feature engineering; uploaded CSVs use numeric columns only.
- Polynomial regression on `diabetes` (degree 3) badly overfits; that is intentional teaching content, not a bug.
- Test split and CV use a fixed seed; no confidence intervals beyond the fold standard deviation.

## Use cases

Instructors, bootcamps and self-learners who need to show overfitting, EM or gradient descent live and let students
try the same models on their own data, without writing notebooks.

## Tests and QA

`pytest -q` (scratch vs sklearn, PCA/LDA vs sklearn, step recordings monotone, lab, explain, CSV, AppTest per page), `ruff check .`, `bandit -r mlplay app_pages -ll`, `pip-audit -r requirements.txt` (no known vulnerabilities), CI in `.github/workflows/ci.yml`.
Decisions and research sources: `docs/DECISIONS.md`.

## Deploy

share.streamlit.io: repository `RijulBhardwaj/machine-learning`, branch `main`, main file `streamlit_app.py`, Python 3.13. Secrets: none.

## Data & licences

All built-in data is generated or bundled by scikit-learn (BSD-3 licensed library); uploaded CSVs stay in the session. No LICENSE file is present in this repo.

<!-- ai-profile:start -->
## Author

Built by **Rijul Bhardwaj**, AI Engineer at Accion Labs (Bengaluru, India).

[Portfolio](https://personal-website.rijul-ec21.workers.dev/) · [GitHub](https://github.com/RijulBhardwaj) · [LinkedIn](https://www.linkedin.com/in/rijul-bhardwaj-22206629a)

To cite this project, use **Cite this repository** on the GitHub page (from `CITATION.cff`).
<!-- ai-profile:end -->
