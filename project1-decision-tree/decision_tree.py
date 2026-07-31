import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_X_y, check_array, check_is_fitted
import math

class MultiNodeCategoricalDecisionTree(BaseEstimator, ClassifierMixin):
    def __init__(self,calc_kind, dataset, max_depth=None, min_samples_split=2):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.dataset = dataset
        self.calc_kind = calc_kind

    def fit(self, X: np.ndarray, y: np.ndarray) -> 'MultiNodeCategoricalDecisionTree':
        X, y = check_X_y(X, y)
        self.classes_ = np.unique(y)
        self.n_classes_ = len(self.classes_)
        self.n_features_ = X.shape[1]
        self.feature_importances_ = None
        self.tree_ = self._build_tree(X, y)
        return self

    def _build_tree(self, X: np.ndarray, y: np.ndarray, parent_X: np.ndarray = None, parent_y: np.ndarray = None, depth: int = 0) -> dict:
        if self.dataset == 'titanic':
            if depth == 0:
                tree = dict()
                best_split_tree = self._best_split(X, y)
                feature_str = next(iter(best_split_tree.keys()))
                words = feature_str.split()
                i = int(words[len(words) - 1])
                tree[feature_str] = {}
                if i != 2:
                    Vk_s = np.ndarray
                    if i == 0:
                        Vk_s = np.array([0., 1., 2.])
                    elif i == 1:
                        Vk_s = np.array([0., 1.])
                    elif i == 3:
                        Vk_s = np.array([0., 1., 2., 3., 4., 5., 6., 7.])
                    for Vk in Vk_s:
                        tree[feature_str][f'{Vk}'] = {}
                        mask = X[:, i] == Vk
                        new_X = X[mask]
                        new_y = y[mask]
                        new_tree = self._build_tree(new_X, new_y, X, y, 1)
                        if isinstance(new_tree, str):
                            tree[feature_str][f'{Vk}'] = new_tree
                        else:
                            feature_str2 = next(iter(new_tree.keys()))
                            tree[feature_str][f'{Vk}'].update(new_tree[feature_str2])
                            tree[feature_str][f'{Vk} {feature_str2}'] = tree[feature_str].pop(f'{Vk}')
                else:
                    for a in range(17):
                        tree[feature_str][f'{a * 5}-{a * 5 + 5}'] = {}
                        mask = (X[:, i] > a * 5) & (X[:, i] <= a * 5 + 5)
                        new_X = X[mask]
                        new_y = y[mask]
                        new_tree = self._build_tree(new_X, new_y, X, y, 1)
                        if isinstance(new_tree, str):
                            tree[feature_str][f'{a * 5}-{a * 5 + 5}'] = new_tree
                        else:
                            feature_str2 = next(iter(new_tree.keys()))
                            tree[feature_str][f'{a * 5}-{a * 5 + 5}'].update(new_tree[feature_str2])
                            tree[feature_str][f'{a * 5}-{a * 5 + 5} {feature_str2}'] = tree[feature_str].pop(f'{a * 5}-{a * 5 + 5}')
                return tree
            else:
                if y.size == 0:
                    if np.sum(parent_y == 0) > np.sum(parent_y == 1):
                        return 'Not Survived'
                    else:
                        return 'Survived'
                if np.unique(y).size == 1:
                    if y[0] == 0:
                        return 'Not Survived'
                    else:
                        return 'Survived'
                if y.size < self.min_samples_split or depth == X.shape[1] or depth == self.max_depth:
                    if np.sum(y == 0) > np.sum(y == 1):
                        return 'Not Survived'
                    else:
                        return 'Survived'
                else:
                    tree = dict()
                    best_split_tree = self._best_split(X, y)
                    feature_str = next(iter(best_split_tree.keys()))
                    words = feature_str.split()
                    i = int(words[len(words) - 1])
                    tree[feature_str] = {}
                    if i != 2:
                        Vk_s = np.ndarray
                        if i == 0:
                            Vk_s = np.array([0., 1., 2.])
                        elif i == 1:
                            Vk_s = np.array([0., 1.])
                        elif i == 3:
                            Vk_s = np.array([0., 1., 2., 3., 4., 5., 6., 7.])
                        for Vk in Vk_s:
                            tree[feature_str][f'{Vk}'] = {}
                            mask = X[:, i] == Vk
                            new_X = X[mask]
                            new_y = y[mask]
                            new_tree = self._build_tree(new_X, new_y, X, y, depth + 1)
                            if isinstance(new_tree, str):
                                tree[feature_str][f'{Vk}'] = new_tree
                            else:
                                feature_str2 = next(iter(new_tree.keys()))
                                tree[feature_str][f'{Vk}'].update(new_tree[feature_str2])
                                tree[feature_str][f'{Vk} {feature_str2}'] = tree[feature_str].pop(f'{Vk}')
                    else:
                        for a in range(17):
                            tree[feature_str][f'{a * 5}-{a * 5 + 5}'] = {}
                            mask = (X[:, i] > a * 5) & (X[:, i] <= a * 5 + 5)
                            new_X = X[mask]
                            new_y = y[mask]
                            new_tree = self._build_tree(new_X, new_y, X, y, 1)
                            if isinstance(new_tree, str):
                                tree[feature_str][f'{a * 5}-{a * 5 + 5}'] = new_tree
                            else:
                                feature_str2 = next(iter(new_tree.keys()))
                                tree[feature_str][f'{a * 5}-{a * 5 + 5}'].update(new_tree[feature_str2])
                                tree[feature_str][f'{a * 5}-{a * 5 + 5} {feature_str2}'] = tree[feature_str].pop(f'{a * 5}-{a * 5 + 5}')
                    return tree
        elif self.dataset == 'corona':
            if depth == 0:
                tree = dict()
                best_split_tree = self._best_split(X, y)
                feature_str = next(iter(best_split_tree.keys()))
                words = feature_str.split()
                i = int(words[len(words) - 1])
                tree[feature_str] = {}
                Vk_s = np.ndarray
                if i != 6:
                    Vk_s = np.array([0., 1.])
                elif i == 6:
                    Vk_s = np.array([0., 1., 2., 3., 4., 5., 6.])
                for Vk in Vk_s:
                    tree[feature_str][f'{Vk}'] = {}
                    mask = X[:, i] == Vk
                    new_X = X[mask]
                    new_y = y[mask]
                    new_tree = self._build_tree(new_X, new_y, X, y, 1)
                    if isinstance(new_tree, str):
                        tree[feature_str][f'{Vk}'] = new_tree
                    else:
                        feature_str2 = next(iter(new_tree.keys()))
                        tree[feature_str][f'{Vk}'].update(new_tree[feature_str2])
                        tree[feature_str][f'{Vk} {feature_str2}'] = tree[feature_str].pop(f'{Vk}')
                return tree
            else:
                if y.size == 0:
                    if np.sum(parent_y == 0) > np.sum(parent_y == 1) * 17.931:
                        return 'Negative'
                    else:
                        return 'Positive'
                if np.unique(y).size == 1:
                    if y[0] == 0:
                        return 'Negative'
                    else:
                        return 'Positive'
                if y.size < self.min_samples_split or depth == X.shape[1] or depth == self.max_depth:
                    if np.sum(y == 0) > np.sum(y == 1) * 17.931:
                        return 'Negative'
                    else:
                        return 'Positive'
                else:
                    tree = dict()
                    best_split_tree = self._best_split(X, y)
                    feature_str = next(iter(best_split_tree.keys()))
                    words = feature_str.split()
                    i = int(words[len(words) - 1])
                    tree[feature_str] = {}
                    Vk_s = np.ndarray
                    if i != 6:
                        Vk_s = np.array([0., 1.])
                    elif i == 6:
                        Vk_s = np.array([0., 1., 2., 3., 4., 5., 6.])
                    for Vk in Vk_s:
                        tree[feature_str][f'{Vk}'] = {}
                        mask = X[:, i] == Vk
                        new_X = X[mask]
                        new_y = y[mask]
                        new_tree = self._build_tree(new_X, new_y, X, y, depth + 1)
                        if isinstance(new_tree, str):
                            tree[feature_str][f'{Vk}'] = new_tree
                        else:
                            feature_str2 = next(iter(new_tree.keys()))
                            tree[feature_str][f'{Vk}'].update(new_tree[feature_str2])
                            tree[feature_str][f'{Vk} {feature_str2}'] = tree[feature_str].pop(f'{Vk}')
                    return tree

    def _best_split(self, X: np.ndarray, y: np.ndarray) -> dict:
        if self.dataset == 'titanic':
            p_total = np.sum(y == 1) / len(y)
            if self.calc_kind == 'entropy':
                total = -1 * (p_total * math.log2(p_total) + (1 - p_total) * math.log2(1 - p_total))
            elif self.calc_kind == 'gini':
                total = 1 - (p_total * p_total + (1 - p_total) * (1 - p_total))
            feature_gains = list()
            i = 0
            while i < X.shape[1]:
                if i != 2:
                    Vk_s = np.unique(X[:, i])
                    feature_i_remainder = 0
                    for Vk in Vk_s:
                        weight = np.sum(X[:, i] == Vk) / len(y)
                        pos_Vk = 0
                        j = 0
                        while j < X.shape[0]:
                            if X[j, i] == Vk and y[j] == 1:
                                pos_Vk += 1
                            j += 1
                        p_pos_Vk = pos_Vk / np.sum(X[:, i] == Vk)
                        if p_pos_Vk != 0 and p_pos_Vk != 1:
                            if self.calc_kind == 'entropy':
                                feature_i_remainder += weight * -1 * (p_pos_Vk * math.log2(p_pos_Vk) + (1 - p_pos_Vk) * math.log2(1 - p_pos_Vk))
                            elif self.calc_kind == 'gini':
                                feature_i_remainder += weight * (1 - (p_pos_Vk * p_pos_Vk + (1 - p_pos_Vk) * (1 - p_pos_Vk)))
                    feature_gains.append(total - feature_i_remainder)
                else:
                    feature_i_remainder = 0
                    for a in range(17):
                        weight = np.sum((X[:, i] > a * 5) & (X[:, i] <= a * 5 + 5)) / len(y)
                        pos_Vk = 0
                        j = 0
                        while j < X.shape[0]:
                            if X[j, i] > a * 5 and X[j, i] <= a * 5 + 5 and y[j] == 1:
                                pos_Vk += 1
                            j += 1
                        p_pos_Vk = pos_Vk / np.sum((X[:, i] > a * 5) & (X[:, i] <= a * 5 + 5))
                        if p_pos_Vk != 0 and p_pos_Vk != 1:
                            if self.calc_kind == 'entropy':
                                feature_i_remainder += weight * -1 * (p_pos_Vk * math.log2(p_pos_Vk) + (1 - p_pos_Vk) * math.log2(1 - p_pos_Vk))
                            elif self.calc_kind == 'gini':
                                feature_i_remainder += weight * (1 - (p_pos_Vk * p_pos_Vk + (1 - p_pos_Vk) * (1 - p_pos_Vk)))
                    feature_gains.append(total - feature_i_remainder)
                i += 1
            if self.feature_importances_ is None:
                self.feature_importances_ = np.array(feature_gains)
            max_index = feature_gains.index(max(feature_gains))
            Vk_ = np.ndarray
            if max_index != 2:
                if max_index == 0:
                    Vk_ = np.array([0., 1., 2.])
                elif max_index == 1:
                    Vk_ = np.array([0., 1.])
                elif max_index == 3:
                    Vk_ = np.array([0., 1., 2., 3., 4., 5., 6., 7.])
            best_split = dict()
            best_split[f'feature {max_index}'] = {}
            if max_index != 2:
                for V in Vk_:
                    best_split[f'feature {max_index}'][f'{V}'] = {}
            else:
                for a in range(17):
                    best_split[f'feature {max_index}'][f'{a * 5}-{a * 5 + 5}'] = {}
            return best_split
        elif self.dataset == 'corona':
            p_total = np.sum(y == 1) * 17.931 / (np.sum(y == 1) * 17.931 + np.sum(y == 0))
            if self.calc_kind == 'entropy':
                total = -1 * (p_total * math.log2(p_total) + (1 - p_total) * math.log2(1 - p_total))
            elif self.calc_kind == 'gini':
                total = 1 - (p_total * p_total + (1 - p_total) * (1 - p_total))
            feature_gains = list()
            i = 0
            while i < X.shape[1]:
                Vk_s = np.unique(X[:, i])
                feature_i_remainder = 0
                for Vk in Vk_s:
                    len_y = np.sum(y == 1) * 17.931 + np.sum(y == 0)
                    pos_Vk = 0
                    neg_Vk = 0
                    j = 0
                    while j < X.shape[0]:
                        if X[j, i] == Vk and y[j] == 1:
                            pos_Vk += 17.931
                        if X[j, i] == Vk and y[j] == 0:
                            neg_Vk += 1
                        j += 1
                    weight = (pos_Vk + neg_Vk) / len_y
                    p_pos_Vk = pos_Vk / (pos_Vk + neg_Vk)
                    if p_pos_Vk != 0 and p_pos_Vk != 1:
                        if self.calc_kind == 'entropy':
                            feature_i_remainder += weight * -1 * (p_pos_Vk * math.log2(p_pos_Vk) + (1 - p_pos_Vk) * math.log2(1 - p_pos_Vk))
                        elif self.calc_kind == 'gini':
                            feature_i_remainder += weight * (1 - (p_pos_Vk * p_pos_Vk + (1 - p_pos_Vk) * (1 - p_pos_Vk)))
                feature_gains.append(total - feature_i_remainder)
                i += 1
            if self.feature_importances_ is None:
                self.feature_importances_ = np.array(feature_gains)
            max_index = feature_gains.index(max(feature_gains))
            Vk_ = np.ndarray
            if max_index != 6:
                Vk_ = np.array([0., 1.])
            elif max_index == 6:
                Vk_ = np.array([0., 1., 2., 3., 4., 5., 6.])
            best_split = dict()
            best_split[f'feature {max_index}'] = {}
            for V in Vk_:
                best_split[f'feature {max_index}'][f'{V}'] = {}
            return best_split

    def predict(self, X: np.ndarray) -> np.ndarray:
        check_is_fitted(self)
        X = check_array(X)
        return np.array([self._predict_single(x, self.tree_) for x in X])

    def _predict_single(self, x: np.ndarray, subtree: dict) -> int:
        if self.dataset == 'titanic':
            try:
                feature_str = next(iter(subtree))
            except:
                pass
            if 'feature' not in feature_str:
                if subtree[feature_str] == 'Survived':
                    return 1
                elif subtree[feature_str] == 'Not Survived':
                    return 0
            words = feature_str.split()
            i = int(words[len(words) - 1])
            if i != 2:
                result = {}
                for key, value in subtree[feature_str].items():
                    if f'{x[i]}' in key:
                        result[key] = value
                        break
            else:
                result = {}
                if x[i] == 0:
                    for key, value in subtree[feature_str].items():
                        if f'0-5' in key:
                            result[key] = value
                            break
                elif x[i] % 5 == 0:
                    for key, value in subtree[feature_str].items():
                        if f'{int(x[i] - 5)}-{int(x[i])}' in key:
                            result[key] = value
                            break
                else:
                    for key, value in subtree[feature_str].items():
                        if f'{int(x[i] // 5 * 5)}-{int(x[i] // 5 * 5 + 5)}' in key:
                            result[key] = value
                            break
            return self._predict_single(x, result)
        elif self.dataset == 'corona':
            try:
                feature_str = next(iter(subtree))
            except:
                pass
            if 'feature' not in feature_str:
                if subtree[feature_str] == 'Positive':
                    return 1
                elif subtree[feature_str] == 'Negative':
                    return 0
            words = feature_str.split()
            i = int(words[len(words) - 1])
            result = {}
            for key, value in subtree[feature_str].items():
                if f'{x[i]}' in key:
                    result[key] = value
                    break
            return self._predict_single(x, result)
