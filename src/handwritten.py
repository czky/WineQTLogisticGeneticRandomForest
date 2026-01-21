import numpy as np
import math

# 1. Math & Metric Helpers
def handwritten_roc_auc(y_true, y_prob):
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    
    pos_mask = (y_true == 1)
    neg_mask = (y_true == 0)
    
    n_pos = np.sum(pos_mask)
    n_neg = np.sum(neg_mask)
    
    if n_pos == 0 or n_neg == 0:
        return 0.5
    
    desc_score_indices = np.argsort(y_prob)
    ranks = np.zeros(len(y_prob))
    ranks[desc_score_indices] = np.arange(1, len(y_prob) + 1)
    
    rank_sum_pos = np.sum(ranks[pos_mask])
    
    # U1 = R1 - n1(n1+1)/2
    u_stat = rank_sum_pos - (n_pos * (n_pos + 1)) / 2
    
    auc = u_stat / (n_pos * n_neg)
    return auc


def handwritten_stratified_kfold(y, n_splits=3, random_seed=42):
    np.random.seed(random_seed)
    
    indices = np.arange(len(y))
    pos_indices = indices[y == 1]
    neg_indices = indices[y == 0]
    
    np.random.shuffle(pos_indices)
    np.random.shuffle(neg_indices)
    
    pos_folds = np.array_split(pos_indices, n_splits)
    neg_folds = np.array_split(neg_indices, n_splits)
    
    splits = []
    for i in range(n_splits):
        val_pos = pos_folds[i]
        val_neg = neg_folds[i]
        val_idx = np.concatenate([val_pos, val_neg])
        
        mask = np.ones(len(y), dtype=bool)
        mask[val_idx] = False
        train_idx = indices[mask]

        np.random.shuffle(train_idx)
        np.random.shuffle(val_idx)
        
        splits.append((train_idx, val_idx))
        
    return splits

# 2. Scaler & Logistic Regression (Existing)
class HandwrittenScaler:
    def __init__(self):
        self.mean_ = None
        self.scale_ = None

    def fit(self, X):
        self.mean_ = np.mean(X, axis=0)
        self.scale_ = np.std(X, axis=0)
        self.scale_[self.scale_ == 0.0] = 1.0
        return self

    def transform(self, X):
        return (X - self.mean_) / self.scale_

    def fit_transform(self, X):
        return self.fit(X).transform(X)


class HandwrittenLR:
    def __init__(self, learning_rate=0.1, max_iter=1000, C=1.0, random_seed=42):
        self.learning_rate = learning_rate
        self.max_iter = max_iter
        self.C = C
        self.random_seed = random_seed
        self.weights = None
        self.bias = None

    def _sigmoid(self, z):
        z = np.clip(z, -250, 250)
        return 1.0 / (1.0 + np.exp(-z))

    def fit(self, X, y):
        if X.shape[1] == 0:
            self.weights = np.array([])
            self.bias = 0.0
            mean_y = np.mean(y)
            self.bias = math.log(mean_y / (1 - mean_y)) if 0 < mean_y < 1 else 0.0
            return self

        np.random.seed(self.random_seed)
        m_samples, n_features = X.shape
        self.weights = np.zeros(n_features)
        self.bias = 0.0
        
        lambda_reg = 1.0 / self.C if self.C > 0 else 0.0

        for _ in range(self.max_iter):
            linear_model = np.dot(X, self.weights) + self.bias
            y_pred = self._sigmoid(linear_model)
            
            dw = (1 / m_samples) * np.dot(X.T, (y_pred - y))
            dw += (lambda_reg / m_samples) * self.weights
            db = (1 / m_samples) * np.sum(y_pred - y)

            self.weights -= self.learning_rate * dw
            self.bias -= self.learning_rate * db
        return self

    def predict_proba(self, X):
        if self.weights is None:
            raise RuntimeError("Model not fit")
        
        if len(self.weights) == 0:
            probs = self._sigmoid(self.bias) * np.ones(X.shape[0])
        else:
            linear_model = np.dot(X, self.weights) + self.bias
            probs = self._sigmoid(linear_model)
            
        return np.vstack((1 - probs, probs)).T

# 3. Handwritten Genetic Algorithm
class HandwrittenGA:

    def __init__(self, 
                 pop_size=20, 
                 generations=10, 
                 mutation_rate=0.1, 
                 c_min=-3.0, 
                 c_max=3.0, 
                 random_seed=42):
        self.pop_size = pop_size
        self.generations = generations
        self.mutation_rate = mutation_rate
        self.c_min = c_min # log10 scale
        self.c_max = c_max # log10 scale
        self.random_seed = random_seed
        
        self.best_mask = None
        self.best_c = None
        self.best_score = -1.0
        self.history = []

    def fit(self, X, y):
        np.random.seed(self.random_seed)
        n_features = X.shape[1]
        population = []
        for _ in range(self.pop_size):
            mask = np.random.randint(0, 2, n_features).astype(bool)
            if not np.any(mask):
                mask[np.random.randint(0, n_features)] = True
                
            log_c = np.random.uniform(self.c_min, self.c_max)
            population.append({'mask': mask, 'log_c': log_c})

        folds = handwritten_stratified_kfold(y, n_splits=3, random_seed=self.random_seed)

        for gen in range(self.generations):
            fitness_scores = []
            
            # 2. Evaluate Fitness
            for ind in population:
                score = self._evaluate(ind, X, y, folds)
                fitness_scores.append(score)
            
            fitness_scores = np.array(fitness_scores)
            
            # Record stats
            gen_best = np.max(fitness_scores)
            self.history.append(gen_best)
            
            best_idx = np.argmax(fitness_scores)
            if fitness_scores[best_idx] > self.best_score:
                self.best_score = fitness_scores[best_idx]
                self.best_mask = population[best_idx]['mask'].copy()
                self.best_c = 10 ** population[best_idx]['log_c']

            # 3. Selection & Reproduction
            new_population = []
            
            # Elitism: keep best
            new_population.append(population[best_idx])
            
            while len(new_population) < self.pop_size:
                # Tournament Selection
                p1 = self._tournament(population, fitness_scores)
                p2 = self._tournament(population, fitness_scores)
                
                # Crossover
                child = self._crossover(p1, p2)
                
                # Mutation
                child = self._mutate(child)
                
                new_population.append(child)
            
            population = new_population
            print(f"  [Handwritten GA] Gen {gen+1}/{self.generations} - Best AUC: {gen_best:.4f}")

        return self

    def _evaluate(self, individual, X, y, folds):
        mask = individual['mask']
        c_val = 10 ** individual['log_c']
        
        # If no features, bad score
        if not np.any(mask):
            return 0.5
            
        X_sub = X[:, mask]
        
        fold_aucs = []
        for train_idx, val_idx in folds:
            X_tr, y_tr = X_sub[train_idx], y[train_idx]
            X_val, y_val = X_sub[val_idx], y[val_idx]
            
            # Scale inside CV (critical for proper eval)
            scaler = HandwrittenScaler()
            X_tr_s = scaler.fit_transform(X_tr)
            X_val_s = scaler.transform(X_val)
            
            # Train simpler LR (fewer iters) for speed during GA
            lr = HandwrittenLR(C=c_val, max_iter=200, learning_rate=0.1)
            lr.fit(X_tr_s, y_tr)
            
            probs = lr.predict_proba(X_val_s)[:, 1]
            auc = handwritten_roc_auc(y_val, probs)
            fold_aucs.append(auc)
            
        return np.mean(fold_aucs)

    def _tournament(self, population, fitness, k=3):
        indices = np.random.randint(0, len(population), k)
        best_i = indices[np.argmax(fitness[indices])]
        return population[best_i]

    def _crossover(self, p1, p2):
        # Uniform crossover for mask
        mask1 = p1['mask']
        mask2 = p2['mask']
        # 50/50 split from parents
        split = np.random.rand(len(mask1)) < 0.5
        new_mask = np.where(split, mask1, mask2)
        
        # Arithmetic average for C
        new_log_c = (p1['log_c'] + p2['log_c']) / 2.0
        
        return {'mask': new_mask, 'log_c': new_log_c}

    def _mutate(self, child):
        # Mutate mask
        mask = child['mask']
        # Flip bits with probability
        mutation_mask = np.random.rand(len(mask)) < self.mutation_rate
        mask[mutation_mask] = ~mask[mutation_mask]
        
        # Ensure not empty
        if not np.any(mask):
            mask[np.random.randint(0, len(mask))] = True
            
        # Mutate C
        if np.random.rand() < self.mutation_rate:
            # Add gaussian noise
            child['log_c'] += np.random.normal(0, 0.5)
            child['log_c'] = np.clip(child['log_c'], self.c_min, self.c_max)
            
        return {'mask': mask, 'log_c': child['log_c']}