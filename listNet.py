import math
from typing import List

import numpy as np
import torch
from catboost.datasets import msrank_10k
from sklearn.preprocessing import StandardScaler


class ListNet(torch.nn.Module):
    '''
    A simple MLP model for implementing the ListNet document ranking architecture. 
    The model could have been significantly more complex, 
    but this wasn't necessary for this exercise.
    '''
    def __init__(self, num_input_features: int, hidden_dim: int):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.model = torch.nn.Sequential(
            torch.nn.Linear(num_input_features, self.hidden_dim),
            torch.nn.ReLU(),
            torch.nn.Linear(self.hidden_dim, 1),
        )

    def forward(self, input_1: torch.Tensor) -> torch.Tensor:
        logits = self.model(input_1)
        return logits


class TrainListNet:
    def __init__(self, n_epochs: int = 5, listnet_hidden_dim: int = 30,
                 lr: float = 0.001, ndcg_top_k: int = 10):
        self._prepare_data()
        self.num_input_features = self.X_train.shape[1]
        self.ndcg_top_k = ndcg_top_k
        self.n_epochs = n_epochs

        self.model = self._create_model(
            self.num_input_features, listnet_hidden_dim)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)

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

        self.X_train = torch.Tensor(self._scale_features_in_query_groups(X_train, self.query_ids_train))
        self.X_test = torch.Tensor(self._scale_features_in_query_groups(X_test, self.query_ids_test))
        self.ys_train = torch.Tensor(y_train)
        self.ys_test = torch.Tensor(y_test)
        

    def _scale_features_in_query_groups(self, inp_feat_array: np.ndarray,
                                        inp_query_ids: np.ndarray) -> np.ndarray:
        '''
        Normalization or standardization to N(0,1) (normal distribution with 0 average and 1 std) 
        of data separately in each group (for each query).
        '''
        scaler = StandardScaler()
        
        for i in np.unique(inp_query_ids):
            inp_feat_array[inp_query_ids == i] = scaler.fit_transform(inp_feat_array[inp_query_ids == i])
            
        return inp_feat_array

    def _create_model(self, listnet_num_input_features: int,
                      listnet_hidden_dim: int) -> torch.nn.Module:
        torch.manual_seed(0)
        net = ListNet(listnet_num_input_features, listnet_hidden_dim)
        return net

    def fit(self) -> List[float]:
        all_ndsgs = []
        
        for e in range(self.n_epochs): 
            self._train_one_epoch()
            ndcg_score = self._eval_test_set()
            all_ndsgs.append(ndcg_score)
            print(f'epoch: {e+1}.\tNDSG@{self.ndcg_top_k} score is {ndcg_score}')
            
        return all_ndsgs

    def _calc_loss(self, batch_ys: torch.FloatTensor,
                   batch_pred: torch.FloatTensor) -> torch.FloatTensor:
        '''
        Calculate loss function, i.e. cross entropy in this case. 
        '''
        P_y_i = torch.softmax(batch_ys, dim=0)
        P_z_i = torch.softmax(batch_pred.flatten(), dim=0)
        return -torch.sum(P_y_i * torch.log(P_z_i))


    def _train_one_epoch(self) -> None:
        '''
        Train one epoch
        '''
        self.model.train()
        
        N_train = self.X_train.shape[0]      
        idx_perm = torch.randperm(N_train)
        
        query_ids_perm = self.query_ids_train[idx_perm]
        X_train_perm = self.X_train[idx_perm]
        y_train_perm = self.ys_train[idx_perm]
        
        unique_ids_train = np.unique(self.query_ids_train)
        np.random.shuffle(unique_ids_train)
        
        for ids in unique_ids_train:
            X_one_query = X_train_perm[query_ids_perm == ids]
            y_one_query = y_train_perm[query_ids_perm == ids]
            N_one_query = X_one_query.shape[0]
            
            self.optimizer.zero_grad()
            if len(X_one_query) > 0:
                batch_pred = self.model(X_one_query)
                batch_loss = self._calc_loss(y_one_query, batch_pred)
                batch_loss.backward(retain_graph=True)
                self.optimizer.step()
            

    def _eval_test_set(self) -> float:
        '''
        Evaluation model performance on test data. 
        '''
        with torch.no_grad():
            self.model.eval()
            ndcgs = []
            
            for idx in np.unique(self.query_ids_test):
                try:
                    X_test_one_query = self.X_test[self.query_ids_test == idx]
                    y_test_one_query = self.ys_test[self.query_ids_test == idx]
                    valid_pred = self.model(X_test_one_query)
                
                    ndcg_k = self._ndcg_k(y_test_one_query, valid_pred, self.ndcg_top_k)
                    #print(f'ndcg_k in _eval = {ndcg_k}')
                except:
                    ndcg_k = 0
                    
                ndcgs.append(ndcg_k)
                
            return np.mean(ndcgs)

    def _ndcg_k(self, ys_true: torch.Tensor, ys_pred: torch.Tensor,
                ndcg_top_k: int) -> float:
        '''
        Exponential version of NDCG@k
        '''
        if len(ys_true) != len(ys_pred):
            raise Exception(f'y_true and y_pred must be the same length')
        
        #ndcg_top_k = min(ndcg_top_k, len(ys_true))
        
        _, argsort = torch.sort(ys_pred.flatten(), descending=True, dim=0)
        ys_true_sorted = ys_true[argsort[:ndcg_top_k]]
        ys_sorted, _ = torch.sort(ys_true_sorted, descending=True, dim=0)
    
        cumsum = 0
        ideal_sum = 0
        
        for i in range(ndcg_top_k):
            cumsum += (2**ys_true_sorted[i].item() - 1)/math.log2(i+2)
            ideal_sum += (2**ys_sorted[i].item() - 1)/math.log2(i+2)
        
        if ideal_sum == 0: 
            return 0
        else:
            return cumsum/ideal_sum
