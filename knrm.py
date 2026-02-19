import string
from collections import Counter
from typing import Dict, List, Tuple, Union, Callable

import nltk
import numpy as np
import math
import pandas as pd
import torch
import torch.nn.functional as F


# Paths to the files and  directories:
glue_qqp_dir = './QQP'
glove_path = './glove.6B/glove.6B.50d.txt'


class GaussianKernel(torch.nn.Module):
    '''
    RBF-kernel realization; performs non-linear data transformation.
    '''
    def __init__(self, mu: float = 1., sigma: float = 1.):
        super().__init__()
        self.mu = mu
        self.sigma = sigma

    def forward(self, x):
        kernel = np.exp( -(x - self.mu)**2 / (2*self.sigma**2) )
        return kernel


class KNRM(torch.nn.Module):
    '''
    Implementation of K-NRM (Kernel Neural Ranking Model) architecture.
    '''
    def __init__(self, embedding_matrix: np.ndarray, freeze_embeddings: bool, kernel_num: int = 21,
                 sigma: float = 0.1, exact_sigma: float = 0.001,
                 out_layers: List[int] = [10, 5]):
        super().__init__()
        self.embeddings = torch.nn.Embedding.from_pretrained(
            torch.FloatTensor(embedding_matrix),
            freeze=freeze_embeddings,
            padding_idx=0
        )

        self.kernel_num = kernel_num
        self.sigma = sigma
        self.exact_sigma = exact_sigma
        self.out_layers = out_layers

        self.kernels = self._get_kernels_layers()

        self.mlp = self._get_mlp()

        self.out_activation = torch.nn.Sigmoid()

    def _get_kernels_layers(self) -> torch.nn.ModuleList:
        '''
        generating a list of all cores (kernel_num) used in the algorithm
        '''
        kernels = torch.nn.ModuleList()
        
        endpoint = 1 - 1/(self.kernel_num - 1)
        
        for mu in np.linspace(-endpoint, endpoint, self.kernel_num - 1):
            kernels.append(GaussianKernel(mu, self.sigma))
            
        kernels.append(GaussianKernel(1, self.exact_sigma))
        
        return kernels
    

    def _get_mlp(self) -> torch.nn.Sequential:
        '''
        Forming an output MLP layer for final ranking based on the Kernels result. 
        The exact structure depends on the out_layers attribute. 
        If out_layers = [], then the MLP becomes a linear layer from kernel_num to 1 (the final relevance score). 
        If out_layers = [10, 5], then the architecture is as follows: kernel_num->ReLU->10->ReLU->5->ReLU->1.
        '''
        in_dim  = self.kernel_num
        layers = []
        
        while self.out_layers:
            out_dim = self.out_layers.pop(0)
            layers.append(torch.nn.Linear(in_dim, out_dim))
            layers.append(torch.nn.ReLU())
            in_dim = out_dim
            
        layers.append(torch.nn.Linear(in_dim, 1))
        
        return torch.nn.Sequential(*layers)
    

    def forward(self, input_1: Dict[str, torch.Tensor], input_2: Dict[str, torch.Tensor]) -> torch.FloatTensor:
        '''
        The model is trained in pairwise mode. 
        '''
        logits_1 = self.predict(input_1)
        logits_2 = self.predict(input_2)

        logits_diff = logits_1 - logits_2

        out = self.out_activation(logits_diff)
        return out
    

    def _get_matching_matrix(self, query: torch.Tensor, doc: torch.Tensor) -> torch.FloatTensor:
        '''
        A "each-to-each" interaction matrix is formed between the words of the first and second questions (request and document). 
        The cosine similarity between the embeddings of individual tokens is used as a measure.
        '''
        query_num = query.shape[1]
        doc_num = doc.shape[1]
        batch_num = doc.shape[0]        
        
        query_emb = self.embeddings(query)
        doc_emb   = self.embeddings(doc)
        
        matching_matrix = torch.einsum(
            'blj,brj->blr',
            F.normalize(query_emb, dim=-1),
            F.normalize(doc_emb, dim=-1)
        )
        # cos = torch.nn.CosineSimilarity(dim=-1)
        # matching_matrix = torch.zeros(batch_num, query_num, doc_num)      
        # for l in range(query_num):
        #     for r in range(doc_num):
        #         matching_matrix[:, l, r] = cos(query_emb[:,l,:], doc_emb[:,r,:])

        return matching_matrix
        
    
    def _apply_kernels(self, matching_matrix: torch.FloatTensor) -> torch.FloatTensor:
        '''
        Applying a kernel to matching_matrix.
        '''
        KM = []
        for kernel in self.kernels:
            # shape = [B]
            K = torch.log1p(kernel(matching_matrix).sum(dim=-1)).sum(dim=-1)
            KM.append(K)

        # shape = [B, K]
        kernels_out = torch.stack(KM, dim=1)
        return kernels_out

    def predict(self, inputs: Dict[str, torch.Tensor]) -> torch.FloatTensor:
        '''
        Applying KNRM to a pair of questions (or query-document).
        '''
        # shape = [Batch, Left], [Batch, Right]
        query, doc = inputs['query'], inputs['document']

        # shape = [Batch, Left, Right]
        matching_matrix = self._get_matching_matrix(query, doc)
        # shape = [Batch, Kernels]
        kernels_out = self._apply_kernels(matching_matrix)
        # shape = [Batch]
        out = self.mlp(kernels_out)
        return out


class RankingDataset(torch.utils.data.Dataset):
    '''
    Text processing class:
    index_pairs_or_triplets — id_left to id_right correlation
    vocab — mapping a word to an index
    oov_val — the value (index) in the dictionary in case the word is not present in the dictionary.
    preproc_func — a text processing and tokenization function
    max_len — the maximum number of tokens in the text
    '''
    def __init__(self, index_pairs_or_triplets: List[List[Union[str, float]]],
                 idx_to_text_mapping: Dict[str, str], vocab: Dict[str, int], oov_val: int,
                 preproc_func: Callable, max_len: int = 30):
        self.index_pairs_or_triplets = index_pairs_or_triplets
        self.idx_to_text_mapping = idx_to_text_mapping
        self.vocab = vocab
        self.oov_val = oov_val
        self.preproc_func = preproc_func
        self.max_len = max_len

    def __len__(self):
        return len(self.index_pairs_or_triplets)

    def _tokenized_text_to_index(self, tokenized_text: List[str]) -> List[int]:
        '''
        Converting processed text after preproc_func into indexes
        '''
        words = self.preproc_func(tokenized_text)
        return [self.vocab[w] if w in self.vocab else self.oov_val for w in words]

    def _convert_text_idx_to_token_idxs(self, idx: int) -> List[int]:
        '''
        Translating id_left/id_right into token indexes in a dictionary
        '''
        text = self.idx_to_text_mapping[idx]
        return self._tokenized_text_to_index(text)

    def __getitem__(self, idx: int):
        '''
        A set of features is returned for a given pair or triplet: several ids and a target, 
        where the features are expressed as word indices in the dictionary.
        '''
        pass


class TrainTripletsDataset(RankingDataset):
    def __getitem__(self, idx):
        query_id, doc1_id, doc2_id, label = self.index_pairs_or_triplets[idx]
        data1_dict = {
            'query'    : self._convert_text_idx_to_token_idxs(query_id)[:self.max_len],
            'document' : self._convert_text_idx_to_token_idxs(doc1_id)[:self.max_len]
        }
        data2_dict = {
            'query'    : self._convert_text_idx_to_token_idxs(query_id)[:self.max_len],
            'document' : self._convert_text_idx_to_token_idxs(doc2_id)[:self.max_len]
        }
        
        return data1_dict, data2_dict, label


class ValPairsDataset(RankingDataset):
    def __getitem__(self, idx):
        query_id, doc_id, label = self.index_pairs_or_triplets[idx]
        data_dict = {
            'query'    : self._convert_text_idx_to_token_idxs(query_id)[:self.max_len],
            'document' : self._convert_text_idx_to_token_idxs(doc_id)[:self.max_len]
        }
        return data_dict, label
        


def collate_fn(batch_objs: List[Union[Dict[str, torch.Tensor], torch.FloatTensor]]):
    '''
    A batch of several training examples for KNRM is compiled.
    '''
    max_len_q1 = -1
    max_len_d1 = -1
    max_len_q2 = -1
    max_len_d2 = -1

    is_triplets = False
    for elem in batch_objs:
        if len(elem) == 3:
            left_elem, right_elem, label = elem
            is_triplets = True
        else:
            left_elem, label = elem
        max_len_q1 = max(len(left_elem['query']), max_len_q1)
        max_len_d1 = max(len(left_elem['document']), max_len_d1)
        if len(elem) == 3:
            max_len_q2 = max(len(right_elem['query']), max_len_q2)
            max_len_d2 = max(len(right_elem['document']), max_len_d2)

    q1s = []
    d1s = []
    q2s = []
    d2s = []
    labels = []

    for elem in batch_objs:
        if is_triplets:
            left_elem, right_elem, label = elem
        else:
            left_elem, label = elem

        pad_len1 = max_len_q1 - len(left_elem['query'])
        pad_len2 = max_len_d1 - len(left_elem['document'])
        if is_triplets:
            pad_len3 = max_len_q2 - len(right_elem['query'])
            pad_len4 = max_len_d2 - len(right_elem['document'])

        q1s.append(left_elem['query'] + [0] * pad_len1)
        d1s.append(left_elem['document'] + [0] * pad_len2)
        if is_triplets:
            q2s.append(right_elem['query'] + [0] * pad_len3)
            d2s.append(right_elem['document'] + [0] * pad_len4)
        labels.append([label])
    q1s = torch.LongTensor(q1s)
    d1s = torch.LongTensor(d1s)
    if is_triplets:
        q2s = torch.LongTensor(q2s)
        d2s = torch.LongTensor(d2s)
    labels = torch.FloatTensor(labels)

    ret_left = {'query': q1s, 'document': d1s}
    if is_triplets:
        ret_right = {'query': q2s, 'document': d2s}
        return ret_left, ret_right, labels
    else:
        return ret_left, labels


class TrainKNRM:
    def __init__(self, glue_qqp_dir: str = glue_qqp_dir, 
                 glove_vectors_path: str = glove_path,
                 min_token_occurancies: int = 1,
                 random_seed: int = 0,
                 emb_rand_uni_bound: float = 0.2,
                 freeze_knrm_embeddings: bool = True,
                 knrm_kernel_num: int = 21,
                 knrm_out_mlp: List[int] = [],
                 dataloader_bs: int = 1024,
                 train_lr: float = 0.001,
                 change_train_loader_ep: int = 5
                 ):
        '''
        min_token_occurancies — the minimum number of times a word (token) must appear in the sample 
                                to avoid being discarded as low-frequency. 
                                If 1, all words present in the dataset are kept.
        emb_rand_uni_bound — half the width of the interval from which embedding vectors are uniformly generated 
                             (if the vector is not present in the GloVe set).
                             For example, emb_rand_uni_bound = 0.2 means then each component of the vector belongs to U(−0.2,0.2).
        freeze_knrm_embeddings — a flag indicating the need for additional training of embeddings, 
                                 and whether gradients will be calculated based on them 
                                 (if True, additional training will not occur).
        knrm_kernel_num — number of kernels in KNRM.
        knrm_out_mlp — configuration of the MLP layer at the KNRM output.
        dataloader_bs — batch size for model training and validation.
        train_lr — learning Rate used when training the KNRM model.
        change_train_loader_ep — how often to change/regenerate the dataset for model training.
        '''
        self.glue_qqp_dir = glue_qqp_dir
        self.glove_vectors_path = glove_vectors_path
        self.glue_train_df = self.get_glue_df('train')
        self.glue_dev_df = self.get_glue_df('dev')
        self.dev_pairs_for_ndcg = self.create_val_pairs(self.glue_dev_df)
        self.min_token_occurancies = min_token_occurancies
        self.all_tokens = self.get_all_tokens(
            [self.glue_train_df, self.glue_dev_df], self.min_token_occurancies)

        self.random_seed = random_seed
        self.emb_rand_uni_bound = emb_rand_uni_bound
        self.freeze_knrm_embeddings = freeze_knrm_embeddings
        self.knrm_kernel_num = knrm_kernel_num
        self.knrm_out_mlp = knrm_out_mlp
        self.dataloader_bs = dataloader_bs
        self.train_lr = train_lr
        self.change_train_loader_ep = change_train_loader_ep

        self.model, self.vocab, self.unk_words = self.build_knrm_model()
        self.idx_to_text_mapping_train = self.get_idx_to_text_mapping(
             self.glue_train_df)
        self.idx_to_text_mapping_dev = self.get_idx_to_text_mapping(
             self.glue_dev_df)

        self.val_dataset = ValPairsDataset(self.dev_pairs_for_ndcg,
               self.idx_to_text_mapping_dev,
               vocab=self.vocab, oov_val=self.vocab['OOV'],
               preproc_func=self.simple_preproc)
        self.val_dataloader = torch.utils.data.DataLoader(
             self.val_dataset, batch_size=self.dataloader_bs, num_workers=0,
             collate_fn=collate_fn, shuffle=False)
        
        #self.train_triplets = self.sample_data_for_train_iter(self.glue_train_df, seed=0)

    def get_glue_df(self, partition_type: str) -> pd.DataFrame:
        '''
        Reading data into a dataframe.
        '''
        assert partition_type in ['dev', 'train']
        glue_df = pd.read_csv(
            self.glue_qqp_dir + f'/{partition_type}.tsv', sep='\t', on_bad_lines='skip', dtype=object)
        glue_df = glue_df.dropna(axis=0, how='any').reset_index(drop=True)
        glue_df_fin = pd.DataFrame({
            'id_left': glue_df['qid1'],
            'id_right': glue_df['qid2'],
            'text_left': glue_df['question1'],
            'text_right': glue_df['question2'],
            'label': glue_df['is_duplicate'].astype(int)
        })
        return glue_df_fin

    def handle_punctuation(self, inp_str: str) -> str:
        '''
        Сlearing a string of punctuation
        '''
        return inp_str.translate(str.maketrans(string.punctuation, ' '*len(string.punctuation)))

    def simple_preproc(self, inp_str: str) -> List[str]:
        '''
        Full string preprocessing. Includes punctuation handling, lowercase conversion, and tokenization.
        '''
        inp_str = self.handle_punctuation(inp_str.strip().lower())
        return nltk.word_tokenize(inp_str)

    def _filter_rare_words(self, vocab: Dict[str, int], min_occurancies: int) -> Dict[str, int]: 
        '''
        Cutting out rare words (tokens).
        '''      
        return {k: v for k,v in vocab.items() if v >= min_occurancies}

    def get_all_tokens(self, list_of_df: List[pd.DataFrame], min_occurancies: int) -> List[str]:
        '''
        List of all tokens presented in the input datasets is generated
        '''      
        q_list = ['text_left', 'text_right']
        all_tokens = []
        
        for df in list_of_df:
            unique_texts = set(df[q_list].values.flatten())
            all_tokens += [t for t_list in map(self.simple_preproc, unique_texts) for t in t_list]
            
        token_dict = self._filter_rare_words(Counter(all_tokens), min_occurancies)
        return list(token_dict.keys())              
     

    def _read_glove_embeddings(self, file_path: str) -> Dict[str, List[str]]:
        '''
        Reading a file of embeddings into a dictionary: the key is a word and the value is an embedding vector.
        '''
        glove_dict = {}
        
        with open(file_path, 'r') as f:
            for line in f: 
                line_split = line.strip().split()
                glove_dict[line_split[0]] = line_split[1:]
                
        return glove_dict
    

    def create_glove_emb_from_file(self, file_path: str, inner_keys: List[str],
                                   random_seed: int, rand_uni_bound: float
                                   ) -> Tuple[np.ndarray, Dict[str, int], List[str]]:
        '''
        matrix - embedding matrix of size NxD, where N is the number of tokens and D is the embedding dimension;
        vocab - a dictionary of size N that associates an embedding index with each word, 
        unk_words - a list of words that are not present in the original embeddings, 
                    and so a random embedding is generated from a uniform distribution.
        'PAD' - token for filling gaps in tensors.
        'OOV' - out of vocabulary token.
        '''
        glove_vocab = self._read_glove_embeddings(file_path)
        #assert glove_vocab, 'Glove vocab is empy'
                
        np.random.seed(random_seed)

        n = len(inner_keys) + 2
        d = len(list(glove_vocab.values())[0])

        vocab = {'PAD': 0,
                 'OOV': 1}

        matrix = np.zeros((n,d))
        matrix[1] = np.random.uniform(-rand_uni_bound, rand_uni_bound, d)

        unk_words = ['PAD','OOV']

        for i, token in enumerate(inner_keys):
            if token in glove_vocab:
                matrix[i+2] = glove_vocab[token]
            else:
                matrix[i+2] = np.random.uniform(-rand_uni_bound, rand_uni_bound, d)
                unk_words.append(token)
                
            vocab[token] = i+2
        
        return matrix, vocab, unk_words
        

    def build_knrm_model(self) -> Tuple[torch.nn.Module, Dict[str, int], List[str]]:
        '''
        Creating an instance of KNRM model and vocabulary
        '''
        emb_matrix, vocab, unk_words = self.create_glove_emb_from_file(
            self.glove_vectors_path, self.all_tokens, self.random_seed, self.emb_rand_uni_bound)
        torch.manual_seed(self.random_seed)
        knrm = KNRM(emb_matrix, freeze_embeddings=self.freeze_knrm_embeddings,
                    out_layers=self.knrm_out_mlp, kernel_num=self.knrm_kernel_num)
        return knrm, vocab, unk_words
    

    def sample_data_for_train_iter(self, inp_df: pd.DataFrame, seed: int
                                   ) -> List[List[Union[str, float]]]:
        '''
        Sampling document triplets for training the KNRM neural network in PairWise mode.
        '''
        #inp_df = inp_df.astype(int)

        all_ids = set(inp_df['id_left']).union(set(inp_df['id_right']))

        left_ids_with_one  = set(inp_df.loc[inp_df.label == 1].id_left.values)
        left_ids_with_zero = set(inp_df.loc[inp_df.label == 0].id_left.values)

        left_ids_with_both = left_ids_with_one.intersection(left_ids_with_zero)
        all_ids_with_both  = set(inp_df[inp_df.id_left.isin(left_ids_with_both)].id_right.values).union(left_ids_with_both)

        out_ids = list(all_ids - all_ids_with_both)

        triplets = []

        #return ids_with_both
        counter = 0

        groups = inp_df[inp_df.id_left.isin(left_ids_with_both)].groupby('id_left')

        for id_left, group in groups:
            one_ids  = group[group.label > 0].id_right.values
            zero_ids = group[group.label == 0].id_right.values

            cur_out_indx = np.random.randint(0, len(out_ids), 100)
            cur_out_ids = [out_ids[i] for i in cur_out_indx]
            #out_ids = out_ids.difference(set(one_ids).union(set(zero_ids)).union({id_left}))

            one_ids  = np.random.permutation(one_ids).tolist()
            zero_ids = np.random.permutation(zero_ids).tolist()

            # counter += 1
            # if counter % 1000 == 0:
            #     print(f'Processed {counter} id_left. Time passed = {int(time.time() - start_time)//60} min {int(time.time() - start_time)%60} sec')

            while one_ids and zero_ids:
                # counter += 1

                id0, id1 = zero_ids.pop(), one_ids.pop()
                #idouts = np.random.choice(out_ids, 2, replace=False)
                idout1, idout2 = cur_out_ids.pop(), cur_out_ids.pop()

                #if np.random.choice(['L','R']) == 'L':
                if np.random.randint(2) == 0:
                    query_id = id_left
                else:
                    query_id, id1 = id1, id_left

                if np.random.randint(2) == 0:
                    triplets.append([query_id, id0, id1, 0])
                    triplets.append([query_id, idout1, id0, 0])
                    triplets.append([query_id, id1, idout2, 1])
                else:
                    triplets.append([query_id, id1, id0, 1])
                    triplets.append([query_id, idout1, id1, 0])
                    triplets.append([query_id, id0, idout2, 1]) 
                    
        return  triplets
        

    def create_val_pairs(self, inp_df: pd.DataFrame, fill_top_to: int = 15,
                         min_group_size: int = 2, seed: int = 0) -> List[List[Union[str, float]]]:
        '''
        Sampling document pairs for the model validation.
        '''
        inp_df_select = inp_df[['id_left', 'id_right', 'label']]
        inf_df_group_sizes = inp_df_select.groupby('id_left').size()
        glue_dev_leftids_to_use = list(
            inf_df_group_sizes[inf_df_group_sizes >= min_group_size].index)
        groups = inp_df_select[inp_df_select.id_left.isin(
            glue_dev_leftids_to_use)].groupby('id_left')

        all_ids = set(inp_df['id_left']).union(set(inp_df['id_right']))

        out_pairs = []

        np.random.seed(seed)

        for id_left, group in groups:
            ones_ids = group[group.label > 0].id_right.values
            zeroes_ids = group[group.label == 0].id_right.values
            sum_len = len(ones_ids) + len(zeroes_ids)
            num_pad_items = max(0, fill_top_to - sum_len)
            if num_pad_items > 0:
                cur_chosen = set(ones_ids).union(
                    set(zeroes_ids)).union({id_left})
                pad_sample = np.random.choice(
                    list(all_ids - cur_chosen), num_pad_items, replace=False).tolist()
            else:
                pad_sample = []
            for i in ones_ids:
                out_pairs.append([id_left, i, 2])
            for i in zeroes_ids:
                out_pairs.append([id_left, i, 1])
            for i in pad_sample:
                out_pairs.append([id_left, i, 0])
        return out_pairs

    def get_idx_to_text_mapping(self, inp_df: pd.DataFrame) -> Dict[str, str]:
        '''
        Providing the dictionary of the index to text mapping.
        '''
        left_dict = (
            inp_df
            [['id_left', 'text_left']]
            .drop_duplicates()
            .set_index('id_left')
            ['text_left']
            .to_dict()
        )
        right_dict = (
            inp_df
            [['id_right', 'text_right']]
            .drop_duplicates()
            .set_index('id_right')
            ['text_right']
            .to_dict()
        )
        left_dict.update(right_dict)
        return left_dict

    def ndcg_k(self, ys_true: np.array, ys_pred: np.array, ndcg_top_k: int = 10) -> float:
        '''
        Implementing NDCG@k metric.
        '''
        def dcg(ys_true, ys_pred):
            argsort = np.argsort(ys_pred)[::-1]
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

    def valid(self, model: torch.nn.Module, val_dataloader: torch.utils.data.DataLoader) -> float:
        '''
        Validation procedure. 
        '''
        labels_and_groups = val_dataloader.dataset.index_pairs_or_triplets
        labels_and_groups = pd.DataFrame(labels_and_groups, columns=['left_id', 'right_id', 'rel'])

        all_preds = []
        for batch in (val_dataloader):
            inp_1, y = batch
            preds = model.predict(inp_1)
            preds_np = preds.detach().numpy()
            all_preds.append(preds_np)
        all_preds = np.concatenate(all_preds, axis=0)
        labels_and_groups['preds'] = all_preds

        ndcgs = []
        for cur_id in labels_and_groups.left_id.unique():
            cur_df = labels_and_groups[labels_and_groups.left_id == cur_id]
            ndcg = self.ndcg_k(cur_df.rel.values.reshape(-1), cur_df.preds.values.reshape(-1))
            if np.isnan(ndcg):
                ndcgs.append(0)
            else:
                ndcgs.append(ndcg)
        return np.mean(ndcgs)

    def train(self, n_epochs: int):
        '''
        KNRM training procedure in parwise mode.
        '''
        opt = torch.optim.SGD(self.model.parameters(), lr=self.train_lr)
        criterion = torch.nn.BCELoss()
        
        def get_train_dataloader(train_df):
            train_triplets = self.sample_data_for_train_iter(train_df, seed=0)
        
            train_dataset = TrainTripletsDataset(train_triplets,
                   self.idx_to_text_mapping_train,
                   vocab=self.vocab, oov_val=self.vocab['OOV'],
                   preproc_func=self.simple_preproc)

            train_dataloader = torch.utils.data.DataLoader(
                train_dataset, 
                batch_size=self.dataloader_bs, 
                num_workers=0,
                collate_fn=collate_fn, 
                sampler=torch.utils.data.RandomSampler(
                    train_dataset,
                    replacement=True,
                    num_samples=8000)
               )
            return train_dataloader
        
        #train_dataloader = get_train_dataloader(self.glue_train_df)
        
        best_ndcg = 0 
        
        for epoch in range(n_epochs):        
            #print(f'============ !!! Epoch #{epoch} begins =============')
            self.model.train()

            if epoch % self.change_train_loader_ep == 0:                 
                train_dataloader = get_train_dataloader(self.glue_train_df)

            for num_btch, (inp1, inp2, y) in enumerate(train_dataloader):
                batch_pred = self.model(inp1,inp2).flatten()
                batch_loss = criterion(batch_pred, y.flatten())
                batch_loss.backward(retain_graph=True)
                opt.step()

                #loss, current = batch_loss.item(), num_btch * obj_s3.dataloader_bs + len(y)
                #print(f"batch number {num_btch}") #, loss: {loss:>7f}, number of items processed:  {current:>5d}")

            self.model.eval()
            ndcg = self.valid(self.model, self.val_dataloader)
            print(f'Epoch {epoch}. NDCG = {ndcg}')

            if ndcg > best_ndcg: 
                best_ndcg = ndcg
                checkpoint = {
                    'epoch': epoch,  # the number of completed epochs
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': opt.state_dict(),
                    'loss': batch_loss,  # the loss value 
                    'best_ndcg': best_ndcg
                    # Other metrics needed for experiments can be added
                }
                torch.save(checkpoint, 'best_knrm_checkpoint.pth')
                torch.save(self.model.state_dict(), 'knrm_mlp.bin')
                
            # if ndcg > 0.925:
            #      break
