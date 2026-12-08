import numpy as np
import streamlit as st
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.preprocessing import StandardScaler

from mlplay import datasets, plots, quiz
from mlplay.decomp import LDAScratch, PCAScratch

st.title("PCA and LDA (from scratch)")
ds = st.sidebar.selectbox("Dataset", ["iris", "wine", "breast_cancer"])
X, y, feats, names = datasets.load(ds)
Xs = StandardScaler().fit_transform(X)
a, b = st.columns(2)
p = PCAScratch(2).fit(Xs)
a.pyplot(plots.projection_fig(p.transform(Xs), y, "PCA (unsupervised: maximise variance)", names))
a.caption(f"Variance explained: {p.explained_variance_ratio_.round(3).tolist()}. "
          f"sklearn agrees: {np.allclose(p.explained_variance_ratio_, PCA(2).fit(Xs).explained_variance_ratio_)}")
nc = min(2, len(np.unique(y)) - 1)
lda = LDAScratch(nc).fit(Xs, y)
b.pyplot(plots.projection_fig(lda.transform(Xs), y, "LDA (supervised: separate classes)", names))
ref = LinearDiscriminantAnalysis(n_components=nc).fit(Xs, y).transform(Xs)
corr = [abs(np.corrcoef(lda.transform(Xs)[:, i], ref[:, i])[0, 1]) for i in range(nc)]
b.caption(f"Correlation with sklearn LDA per axis: {np.round(corr, 4).tolist()}")
quiz.checkpoint("decomp_page", [('PCA ignores class labels. LDA...', ['Also ignores them', 'Uses them to separate classes'], 1, 'LDA maximises between-class over within-class scatter.'), ("PCA's first component is the direction of...", ['Largest variance', 'Smallest variance'], 0, 'Components are eigenvectors ordered by explained variance.')])
