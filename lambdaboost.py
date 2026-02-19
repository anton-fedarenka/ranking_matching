import math
import pickle
import random
from typing import List, Tuple

import numpy as np
import torch
from catboost.datasets import msrank_10k
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor
from tqdm.auto import tqdm


class LambdaBoost:
    '''
    The class implements gradient boosting based on lambda values, 
    i.e., gradient boosting for the ranking problem. 
    It is an analogy of the well-known lambdaMART algorithm.
    '''
    def __init__(self, n_estimators: int = 100, lr: float = 0.5, ndcg_top_k: int = 10,
                 subsample: float = 0.6, colsample_bytree: float = 0.9,
                 max_depth: int = 5, min_samples_leaf: int = 8):
        '''
        n_estimators — the number of trees to build.
        lr — learning rate.
        ndcg_top_k — number of top positions to calculate NDSG@k.
        subsample — the proportion of objects from the sample to train each tree. 
                    The proportion remains the same, but the object subsample itself is updated at each step.
        colsample_bytree — the proportion of features from the sample to train each tree.
                           The proportion is the same for all trees, but the subsample itself is generated at each step separately.
        max_depth — The maximum depth of the tree. DecisionTreeRegressor parameter.
        min_samples leaf — The minimum number of samples required to be at a leaf node. DecisionTreeRegressor parameter.
        '''
        self._prepare_data()

        self.ndcg_top_k = ndcg_top_k
        self.n_estimators = n_estimators
        self.lr = lr
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf

        self.num_subsamples = int(self.X_train.shape[0] * subsample)
        self.num_colsample_bytree = int(self.X_train.shape[1] * colsample_bytree)
        self.trees = None
        self.trees_idx = None


    def _get_data(self) -> List[np.ndarray]:
        '''
        Get a shrunk version of the Microsoft Learning to Rank Dataset (MSRank).
        Each object in the dataset is described by 138 columns. 
        The structure of both training and validation sets is identical. 
        The columns typically represent:
            - Column 0: The label/relevance value.
            - Column 1: The GroupId (query identifier).
            - Columns 2-137: Feature values. 
        '''
        train_df, test_df = msrank_10k()

        X_train = train_df.drop([0, 1], axis=1).values
        y_train = train_df[0].values
        query_ids_train = train_df[1].values.astype(int)

        X_test = test_df.drop([0, 1], axis=1).values
        y_test = test_df[0].values
        query_ids_test = test_df[1].values.astype(int)

        return [X_train, y_train, query_ids_train, X_test, y_test, query_ids_test]

    def _prepare_data(self) -> None:
        """
        Preparing datasets for model training. 
        The procedure includes normalization (standardization) of data separately in each group and creation of tensors.
        """
        (X_train, y_train, self.query_ids_train,
            X_test, y_test, self.query_ids_test) = self._get_data()

        X_train = self._scale_features_in_query_groups(
            X_train, self.query_ids_train)
        X_test = self._scale_features_in_query_groups(
            X_test, self.query_ids_test)

        self.X_train = torch.FloatTensor(X_train)
        self.X_test = torch.FloatTensor(X_test)

        self.ys_train = torch.FloatTensor(y_train).reshape(-1,1)
        self.ys_test = torch.FloatTensor(y_test).reshape(-1,1)

    def _scale_features_in_query_groups(self, inp_feat_array: np.ndarray,
                                        inp_query_ids: np.ndarray) -> np.ndarray:
        '''
        Normalization or standardization to N(0,1) (normal distribution with 0 average and 1 std) 
        of data separately in each group (for each query).
        '''
        for cur_id in np.unique(inp_query_ids):
            mask = inp_query_ids == cur_id
            tmp_array = inp_feat_array[mask]
            scaler = StandardScaler()
            inp_feat_array[mask] = scaler.fit_transform(tmp_array)

        return inp_feat_array

    def _train_one_tree(self, cur_tree_idx: int,
                        train_preds: torch.FloatTensor
                        ) -> Tuple[DecisionTreeRegressor, np.ndarray]:
        '''
        The method for training one tree. 
        cur_tree_idx — current tree index; also used as random seed in DecisionTreeRegressor. 
        train_preds — total predictions of all previous trees (for calculating lambdas).  
        '''
        lambdas = torch.zeros_like(train_preds)
        
        for cur_id in np.unique(self.query_ids_train):
            mask = self.query_ids_train == cur_id
            ys_true_cur  = self.ys_train[mask]
            train_preds_cur = train_preds[mask]
            
            lambdas[mask] = self._compute_lambdas(ys_true_cur, train_preds_cur)
        
        idx_samples = np.random.choice(self.X_train.shape[0], self.num_subsamples, replace=True)
        idx_colsamples = np.random.choice(self.X_train.shape[1], self.num_colsample_bytree, replace=False)
        
        X_train_cur = self.X_train[idx_samples,:][:,idx_colsamples]
        tree = DecisionTreeRegressor(max_depth=self.max_depth, min_samples_leaf=self.min_samples_leaf, random_state=cur_tree_idx)               
        tree.fit(X_train_cur, lambdas[idx_samples])
        
        return tree, idx_colsamples
    

    def _calc_data_ndcg(self, queries_list: np.ndarray,
                        true_labels: torch.FloatTensor, preds: torch.FloatTensor) -> float:
        '''
        Calculates the average NDSG@k value across all queries. 
        '''
        ndcgs = []
        
        for cur_id in np.unique(queries_list): 
            
            mask = queries_list == cur_id
            
            true_cur = true_labels[mask]
            preds_cur = preds[mask]
            
            ndcg_cur = self._ndcg_k(true_cur.flatten(), preds_cur.flatten(), self.ndcg_top_k)
            
            if math.isnan(ndcg_cur): 
                ndcg_cur = 0
                
            ndcgs.append(ndcg_cur)
            
        if len(ndcgs) == 0:
            return 0
        else:
            return sum(ndcgs)/len(ndcgs)
        

    def fit(self):
        '''
        n_estimators trees are trained, but only those trees that improve the NDCG@k value are retained.
        '''
        np.random.seed(0)
        
        self.trees = []
        self.trees_idx = []
        preds = torch.zeros_like(self.ys_train)
        test = torch.zeros_like(self.ys_test)
        
        self.best_ndcg = 0
        best_tree = 0
        
        for k in tqdm(range(1, self.n_estimators+1)): 
         
            cur_tree, cur_cols_idx = self._train_one_tree(k, preds)
            
            cur_pred_lambdas = cur_tree.predict(self.X_train[:,cur_cols_idx]).reshape(-1,1)
            cur_test_lambdas = cur_tree.predict(self.X_test[:,cur_cols_idx]).reshape(-1,1)
            
            preds -= self.lr * cur_pred_lambdas
            test -= self.lr * cur_test_lambdas
            
            self.trees.append(cur_tree)
            self.trees_idx.append(cur_cols_idx)
            
            train_ndcg = self._calc_data_ndcg(self.query_ids_train, self.ys_train.reshape(-1,), preds.reshape(-1,))
            test_ndcg = self._calc_data_ndcg(self.query_ids_test, self.ys_test.reshape(-1,), test.reshape(-1,))
                       
            if test_ndcg > self.best_ndcg: 
                self.best_ndcg = test_ndcg
                best_tree = k
                
        self.trees = self.trees[:best_tree]
        self.trees_idx = self.trees_idx[:best_tree]
        

    def predict(self, data: torch.FloatTensor) -> torch.FloatTensor:
        '''
        Produces the model prediction by applying a trained boosting algorithm. 
        data — NxD data tensor, where N is the number of objects, and D is number of features.
        '''
        if not self.trees or len(self.trees) == 0:
            raise Exception('No fitted trees found')
            
        data_preds = torch.zeros(data.shape[0], 1)
        
        for tree, idx_cols in zip(self.trees, self.trees_idx):
            data_preds -= self.lr * tree.predict(data[:,idx_cols]).reshape(-1,1)
            
        return data_preds
            

    def _compute_lambdas(self, y_true: torch.FloatTensor, y_pred: torch.FloatTensor) -> torch.FloatTensor:
        '''
        Computes the lambdas to train each tree. 
        '''
        ideal_dcg = self._ideal_dcg(y_true)
        
        if ideal_dcg == 0: 
            return 0
    
        # calculating the order of documents according to relevance assessments
        #_, rank_order = torch.sort(y_true, descending=True, axis=0)
        rank_order = torch.LongTensor(range(y_true.shape[0])).reshape(-1,1)

        rank_order += 1
        
        def compute_labels_in_batch(y_true):    
            rel_diff = y_true - y_true.t()
            
            pos_pairs = (rel_diff > 0).type(torch.float32)
            neg_pairs = (rel_diff < 0).type(torch.float32)
            Sij = pos_pairs - neg_pairs
            return Sij
    
        with torch.no_grad():
            # getting all pairwise differences of scores in the batch 
            pos_pairs_score_diff = 1.0 + torch.exp((y_pred - y_pred.t()))
        
            # Pairs are marked as follows: 
            # 1 if the first document is more relevant, 
            # -1 if the second document is more relevant.
            Sij = compute_labels_in_batch(y_true)
            # calculating the change in gain due to permutations
            gain_diff = torch.pow(2.0, y_true) - torch.pow(2.0, y_true.t())
        
            # calculating the change in discounter denominators
            decay_diff = (1.0 / torch.log2(rank_order + 1.0)) - (1.0 / torch.log2(rank_order.t() + 1.0))

            # calculating the NDCG change
            delta_ndcg = torch.abs(gain_diff * decay_diff / ideal_dcg)
            # calculating lambdas
            lambda_update =  (0.5 * (1 - Sij) - 1 / pos_pairs_score_diff) * delta_ndcg
            lambda_update = torch.sum(lambda_update, dim=1, keepdim=True)
        
            return lambda_update 
        
        
    def _ndcg_k(self, ys_true, ys_pred, ndcg_top_k) -> float:
        '''
        Exponential version of NDCG@k
        '''
        def dcg(ys_true, ys_pred):
            _, argsort = torch.sort(ys_pred, descending=True, dim=0)
            argsort = argsort[:ndcg_top_k]
            ys_true_sorted = ys_true[argsort]
            ret = 0
            for i, l in enumerate(ys_true_sorted, 1):
                ret += (2 ** l - 1) / math.log2(1 + i)
            return ret
        
        ideal_dcg = dcg(ys_true, ys_true)
        pred_dcg = dcg(ys_true, ys_pred)
        
        if ideal_dcg == 0: 
            return 0
        else:
            return (pred_dcg / ideal_dcg).item()
    
    
    def _ideal_dcg(self, ys_true: torch.FloatTensor) -> float:
        ys_true_sorted, _ = torch.sort(ys_true, descending=True, dim=0)
        ret = 0
        for i, l in enumerate(ys_true_sorted, 1):
            ret += (2 ** l - 1) / math.log2(1 + i)
        return ret

    def save_model(self, path: str):
        '''
        Save the trained model and parameters.
        '''
        state = {
            'max_depth' : self.max_depth,
            'min_samples_leaf' : self.min_samples_leaf,
            'lr' : self.lr,
            'num_colsample_bytree' : self.num_colsample_bytree,
            'num_subsamples' : self.num_subsamples,
            'trees' : self.trees,
            'trees_idx' : self.trees_idx,
        }
        
        f = open(path, 'wb')
        pickle.dump(state, f)
    
    def load_model(self, path: str):
        '''
        Load the saved model inplace. 
        '''
        state = pickle.load(open(path, 'rb'))

        self.min_samples_leaf = state['min_samples_leaf']
        self.max_depth = state['max_depth']
        self.lr = state['lr']
        self.num_colsample_bytree = state['num_colsample_bytree'],
        self.num_subsamples = state['num_subsamples'],
        self.trees = state['trees']
        self.trees_idx = state['trees_idx']


