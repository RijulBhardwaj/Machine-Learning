import streamlit as st

st.title("ML Playground")
st.write("An interactive teaching tool: pick a built-in dataset and an algorithm, change its "
         "hyperparameters, and see how it behaves. All data comes from scikit-learn; nothing is downloaded.")
st.markdown("""
- **Supervised**: KNN, logistic regression, naive Bayes, SVM, decision trees, and linear / polynomial / ridge regression
  (including from-scratch NumPy versions). Train/test metrics, confusion matrix or residuals, 2D decision regions, learning curve.
- **Unsupervised**: K-Means, Gaussian mixture (sklearn and from-scratch EM), agglomerative, DBSCAN. Elbow and silhouette charts,
  2D cluster plot, PCA explained variance.
- **Compare models**: 5-fold cross-validation table across all models on one dataset.
- **Step-through**: replay gradient descent on its loss surface, k-means iterations and EM steps.
- **Bias-variance lab**: complexity slider with train vs cross-validated curves.
- **Hyperparameter search**: grid vs random search sampled over a CV-score heatmap.
- **Explain model**: permutation importance and partial dependence.
- **PCA / LDA**: from-scratch NumPy versions checked against scikit-learn.
- Every page ends with checkpoint questions. Supervised page also accepts your own CSV.
""")
