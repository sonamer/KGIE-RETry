# KGIE

# 1.Title

KGIE: Knowledge Graph Convolutional Network for Recommender System with Interactive Embedding

# 2.Dataset

MovieLens-20M: https://grouplens.org/datasets/movielens/

MovieLens-1M: https://grouplens.org/datasets/movielens/

Dianping-Food: https://www.dianping.com/

Last.FM: https://grouplens.org/datasets/hetrec-2011/

Yelp: https://www.yelp.com/dataset/

Book-Crossing: http://www2.informatik.uni-freiburg.de/

# 3.Code

3.1 First, run the  __preprocess.py__ file.

3.2 Run __main.py__ to train the model.

# 4.Overall framework

![PNG](/Overall_Architecture.png)

# 5.Requirement

This code runs in a Python 3.13.x environment.

* Torch == 2.7.x+Cuda 12.8
* Numpy == 2.3.x
* Pandas == 2.3.x or 3.0.x

# 6.Citation

If you want to use our codes in your research, please cite:

```
@article{LI2024111813,
title = {KGIE: Knowledge graph convolutional network for recommender system with interactive embedding},
journal = {Knowledge-Based Systems},
pages = {111813},
year = {2024},
issn = {0950-7051},
doi = {https://doi.org/10.1016/j.knosys.2024.111813}
}
```
