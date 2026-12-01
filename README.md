# Machine Learning Final Project - Predicting Flight Delays

This project focuses on predicting if flights will be delayed by at least 15 minutes based on only pre-departure data or if post-departure data plays a part in flights being delayed by at least 15 minutes.  

## Specifications

This project uses Python 3.14.6 and the following packages and package versions:

- Pandas 3.0.5
- Scikit-learn 1.9.0
- Numpy 2.5.3
- Matplotlib 3.11.1

The random seed used for this project is ```6470```.  

_Note:_ Each model should only take 5 to 10 seconds on average to be fitted with the data included in this project.  

## Using the Included Data

There is a g-zipped tarball file in the root directory of this project that contains the three months used for training, validating, and testing the models.  To extract that data for usage, please run the following command:

```bash
tar -xzvf archive.tar.gz
```

## Terminal Commands for Running the Models

**Baseline:**

```bash
python baseline.py --airports ATL ORD DEN
```

**Logistic Regression (Non-leaky):**

```bash
python logistic_regression.py --airports ATL ORD DEN
```

**Logistic Regression (Leaky):**

```bash
python logistic_regression_leakage.py --airports ATL ORD DEN
```

**Random Forest (Non-leaky):**

```bash
python random_forest.py --airports ATL ORD DEN
```

**Random Forest (Leaky):**

```bash
python random_forest_leakage.py --airports ATL ORD DEN
```

**Histogram-based Gradient Boosting (Non-leaky):**

```bash
python hist_gradient_boosting.py --airports ATL ORD DEN
```

**Histogram-based Gradient Boosting (Leaky):**

```bash
python hist_gradient_boosting_leakage.py --airports ATL ORD DEN
```

_Note:_ If you want to see the tuning runs, please add the ```--tune``` flag to the non-leaky model commands, as follows:

```bash
python logistic_regression.py --airports ATL ORD DEN --tune
python random_forest.py --airports ATL ORD DEN --tune
python hist_gradient_boosting.py --airports ATL ORD DEN --tune
```

_Note:_ There are two other arguments that can be passed into each command, specifically the ```--balanced``` flag for running balanced models and the ```--data-dir``` flag for specifying where the data lives locally if the files containing the data are in a subdirectory of the project rather than the root directory.  

## AI Disclosure

I did make use of Claude to help brainstorm ideas for different kinds of experiments along with specific implementations of a couple of the first models used.  I also used Claude to help me debug the rest of the models I implemented myself.  I did use Claude to help me figure out and implement some of the encoders, cross-validation methods, and tuners once I got the overall models implemented and debugged.  Claude did implement the helper functions so I can use them for each model.  