# Face clustering from scratch

Can a program sort photos by person without being told who anyone is? We tried it on 400 photos of 40 people.

First we shrink each photo to its most useful numbers, then we group similar ones. We wrote PCA, K-Means and Gaussian mixtures (GMM) ourselves. The autoencoder is a small neural network in PyTorch.

| Shrink with | Group with | Accuracy | F1 score |
|---|---|---|---|
| PCA | K-Means | **74.0%** | **0.753** |
| PCA | GMM | 66.0% | 0.655 |
| Autoencoder | K-Means | 63.5% | 0.599 |
| Autoencoder | GMM | 57.5% | 0.580 |

These are results on 200 photos kept aside for testing. The simplest pair won. The best PCA results used 60 groups for 40 people, which makes a high score easier, because one person can fill several groups.

## Run it

Open `test.ipynb`. You need NumPy, pandas, scikit-learn, SciPy, Matplotlib, seaborn, Pillow and PyTorch. The photos (the ORL face dataset) are in `data`.

## Made by

Adham Anas, Abdelrahman Amgad and Badr Elsayed, for a pattern recognition course at Alexandria University.
