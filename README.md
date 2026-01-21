# Wine quality prediction based on a "from scratch" implementation of Logistic Regression and Genetic Algorithms

## Abstract
This project addresses the dual challenge of feature redundancy and hyper-parametrization sensitivity in binary classification tasks within the physicochemical domain. While high-variance models such as Random Forests often establish state-of-the-art accuracy, they function as opaque systems, obscuring causal relationships. Conversely, Generalized Linear Models (GLMs) offer statistical interpretability but are prone to underfitting in uncurated feature spaces.

The proposed solution is a hybrid Genetic Algorithm (GA) that simultaneously optimizes the feature subspace and the regularization strength of a Logistic Regression (LR) classifier. By implementing the optimization logic and gradient descent solvers from first principles (scratch), this project validates that a parsimonious, interpretable model can achieve competitive predictive performance against black-box ensembles.

## 1. Mathematical framework
The core methodology couples a stochastic optimization engine (the Genetic Algorithm) with a parametric statistical model (Regularized Logistic Regression).

### 1.1. Regularized logistic regression
The predictive model aggregates input features into a scalar logit $z$ via a linear combination, where $w$ represents the coefficient vector and $b$ the bias term:
$$z = w^{T}x + b = \sum_{j=1}^{n}w_{j}x_{j} + b$$

The logit is mapped to a probability $\hat{y} \in (0,1)$ using the sigmoid activation function, describing the conditional probability $P(y=1|x)$:
$$\hat{y} = \sigma(z) = \frac{1}{1+e^{-z}}$$

To estimate parameters $w$ and $b$, we minimize the Binary Cross-Entropy loss augmented with an $L_2$ regularization penalty (Ridge Regression) to prevent overfitting. The cost function is defined as:
$$J_{reg}(w,b) = -\frac{1}{N}\sum_{i=1}^{N}[y^{(i)}\log(\hat{y}^{(i)}) + (1-y^{(i)})\log(1-\hat{y}^{(i)})] + \frac{1}{2C}||w||_{2}^{2}$$

The hyperparameter $C$ controls the inverse regularization strength; a smaller $C$ imposes a heavier penalty, driving weights toward zero.

### 1.2. Evolutionary optimization for the Genetic Algorithm
The optimal feature subset and the regularization strength $C$ are interdependent. A Genetic Algorithm is employed to co-evolve these parameters. A candidate solution (chromosome) is encoded as $\mathcal{C}=[m, \gamma]$:
- Feature Mask ($m$): A binary vector where $m_j \in \{0,1\}$ determines feature inclusion.
- Regularization ($\gamma$): Represents $\log_{10}(C)$, allowing search across orders of magnitude.

The evolutionary operators include:
* Selection: Tournament selection ($k=3$) to maintain pressure while preserving diversity.
* Crossover: A hybrid approach using Uniform Crossover for the binary mask and Arithmetic Averaging for the continuous parameter $\gamma$.
* Mutation: Bit-flip mutation ($p=0.1$) for the mask and Gaussian noise perturbation for $\gamma$.

## 2. Implementation from first principles
To avoid the "black-box" effect of high-level libraries, the core algorithms were implemented using only Python and NumPy.

### 2.1. Gradient descent derivation
The model parameters are updated via Batch Gradient Descent. The gradients for the weights ($w$) and bias ($b$) are derived explicitly, ensuring the regularization penalty $\lambda = \frac{1}{C}$ is applied only to the weights and not the bias term.

The update rules implemented in handwritten.py are:
$$\frac{\partial J}{\partial w} = \frac{1}{m}X^{T}(\hat{y}-y) + \frac{\lambda}{m}w$$
$$\frac{\partial J}{\partial b} = \frac{1}{m}\sum(\hat{y}-y)$$

### 2.2 Mann-Whitney U Statistic for ROC-AUC
Calculating the Area Under the Curve (AUC) via integration is computationally expensive during evolutionary training. The implementation utilizes the equivalence between the AUC and the Mann-Whitney U statistic to compute the metric in $O(N \log N)$ time.
$$AUC = \frac{U_{1}}{n_{1}n_{0}} \quad \text{where} \quad U_{1} = R_{1} - \frac{n_{1}(n_{1}+1)}{2}$$
Here, $R_1$ is the sum of ranks for the positive class.

## 3. Experimental results based on the WineQT Dataset
The handwritten implementation was benchmarked against Scikit-Learn baselines using the WineQT dataset. The handwritten implementation achieved parity with the library-based solvers, validating the correctness of the mathematical derivations.

| Model | CV ROC-AUC | Test ROC-AUC | Test F1 | Implementation |
| :--- | :--- | :--- | :--- | :--- |
| **Sklearn LR Baseline** | 0.8185 | 0.8237 | 0.7918 | Library |
| **Sklearn LR + GA** | 0.8242 | 0.8231 | 0.7787 | Hybrid |
| **Handwritten LR** | 0.8143 | 0.8235 | 0.7951 | **From Scratch** |
| **Handwritten LR + GA** | 0.8221 | 0.8219 | 0.7750 | **From Scratch** |
| **Random Forest** | 0.8605 | 0.8813 | 0.8263 | Library |

_Note: Data sourced from experiment results._

***The final model reduces the feature space by approximately 36% while maintaining an ROC-AUC of ~0.824, offering a resource-efficient alternative to ensemble methods.***

## 4. Usage
Prerequisites:
* Python 3.8+
* NumPy
* Scikit-Learn (for baseline comparisons only)

Running the Experiment
To execute the full comparison pipeline, including data loading, training of baselines, and execution of the handwritten genetic algorithm:

```bash
python -m src.main --data "WineQT.csv" --out "results"
```

The script will generate:
* results.json: Performance metrics for all models.
* roc_curves.png: Comparative ROC curves.
* ga_history_handwritten.png: Fitness evolution over generations.

## References
1. P. Cortez et al. Modeling wine preferences by data mining from physicochemical properties. Decision Support Systems, 2009.
2. L. Breiman. Random forests. Machine Learning, 2001.
3. D. W. Hosmer Jr et al. Applied Logistic Regression. 3rd Edition, 2013.
4. I. Guyon and A. Elisseeff. An introduction to variable and feature selection. JMLR, 2003.
5. H. B. Mann and D. R. Whitney. On a test of whether one of two random variables is stochastically larger than the other. Annals of Mathematical Statistics, 1947.
6. D. E. Goldberg. Genetic Algorithms in Search, Optimization, and Machine Learning. 1989.

_This repository serves as the supplementary material for the project "Wine Quality Prediction: Logistic Regression + Genetic Algorithms + Random Forest"._