# Upgrade decisions (v2)

## Research (sources)
- TensorFlow Playground paper, direct manipulation + smooth animation engage learners, but it works on 2D synthetic data only and does not explain the maths: https://arxiv.org/pdf/1708.03788 ; critique in CNN Explainer https://arxiv.org/pdf/2004.15004
- MLU-Explain, scrollytelling visual essays (trees, double descent); no reported learning-outcome evaluation found: https://mlu-explain.github.io
- scikit-learn inspection gallery, permutation importance (caveat: meaningless for a poor model, correlated features) and partial dependence: https://scikit-learn.org/stable/modules/permutation_importance.html , https://scikit-learn.org/stable/modules/partial_dependence.html
- Takeaway: learners value (1) direct manipulation with immediate feedback, (2) seeing the algorithm iterate, (3) transfer to realistic data. The app had (1) but lacked (2) and (3).
- Persona: a data-science instructor or bootcamp student who needs to show overfitting, EM and gradient descent live, and then try the same model on their own CSV.

## Elephant / goldfish table

| Item | Elephant (repo memory, deploy limits) | Goldfish (first-time user) | Verdict |
|---|---|---|---|
| Supervised / Unsupervised / Compare pages | Tested, fast, small data | Clear | KEEP |
| Scratch algorithms vs sklearn tests | Core credibility | Invisible to learners | KEEP |
| Step-through of GD / k-means / EM | Scratch code exists; EM deterministic so prefixes can be re-run; cheap | "Aha" in 10 s | ADD |
| Bias-variance lab | validation_curve is cheap on small data; poly degree explodes with many features, so capped at 3 | Core concept, instantly visible | ADD |
| Explain model (permutation importance, PDP) | sklearn.inspection, CPU-cheap | Answers "why did it predict that" | ADD |
| PCA / LDA scratch | README admitted those files were empty | Visible projection plot | ADD |
| Upload CSV | 10 MB cap, numeric columns only, 5000 rows | Lets users try their own data | ADD (supervised page) |
| Quiz questions | Content-heavy | Useful | IMPROVE: one checkpoint question on the lab page only; rest deferred |
| Hyperparameter search viz (grid/random/Optuna-lite) | Adds a dependency or sizeable code | Less immediate than the above | ADDED later as a grid vs random SVM search page (`mlplay/search.py`) |
