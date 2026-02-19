import os
import string
from collections import Counter
from itertools import compress
from typing import Dict, List, Tuple, Union, Callable

import faiss
import nltk
import numpy as np
import math
import pandas as pd
import torch
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence

from sklearn.preprocessing import normalize

from flask import Flask, request, jsonify
import json
from langdetect import detect
import time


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
    ----------------------------------
        weight_state_dict — saved state of a preliminary trained KNRM model;
        freeze_embeddings — a flag indicating the need for additional training of embeddings, 
                            and whether gradients will be calculated based on them 
                            (if True, additional training will not occur);
        kernel_num — number of kernels in KNRM;
        sigma — kernel "width";
        exact_sigma — the sigma value for the edge kernel in which mu is one ;
        out_layers— configuration of the MLP layer at the KNRM output.
    '''
    def __init__(self, 
                 weight_state_dict: dict, 
                 freeze_embeddings: bool = True, 
                 kernel_num: int = 21,
                 sigma: float = 0.1,
                 exact_sigma: float = 0.001,
                 out_layers: List[int] = []):
        super().__init__()
        # Loading pre-trained embeddings:
        self.embeddings = torch.nn.Embedding.from_pretrained(
            torch.FloatTensor(weight_state_dict['embeddings.weight']),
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
        
        # Loading pre-trained model state:
        self.load_state_dict(weight_state_dict)
        torch.set_grad_enabled(False)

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
        Forward run. The model is trained in pairwise mode. 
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
        query_emb = self.embeddings(query)
        doc_emb   = self.embeddings(doc)
        
        matching_matrix = torch.einsum(
            'blj,brj->blr',
            F.normalize(query_emb, dim=-1),
            F.normalize(doc_emb, dim=-1)
        )
        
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
        Applying KNRM to a pair of query-document.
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
    
    
class Promt:
    '''
    The main class that implements all the functionality required for the task: 
    data preprocessing, preliminary selection of candidates, and their subsequent ranking by the KNRM model.
    ----------------------------------------------
    Data accessible through environment variables:
        EMB_PATH_KNRM — the KNRM embedding matrix obtained as part of the solution to the KNRM model implementation.
                        The order of tokens corresponds to the one specified by the VOCAB_PATH dictionary;
        VOCAB_PATH — json token dictionary; 
        MLP_PATH — path to the file with the trained KNRM model uploaded to the system;
        EMB_PATH_GLOVE — raw GLOVE embeddings;
    '''
    def __init__(self):
        
        self.knrm_emb   = torch.load(os.environ['EMB_PATH_KNRM'])['weight']       
        self.knrm_state = torch.load(os.environ['MLP_PATH'])
        self.knrm_vocab = json.load(open(os.environ['VOCAB_PATH'],'r'))        
        self.knrm_state['embeddings.weight'] = self.knrm_emb
        self.glove_vocab, self.glove_emb  = self._read_glove_file(os.environ['EMB_PATH_GLOVE'])        
        
        self.text_max_len = 30
        self.primary_candidats_num = 100
        self.topk = 10
        
# # ========== !!! This part for debuggin only !!! =================
#         self.knrm_emb   = torch.load(knrm_emb_file_path)['weight']
#         self.knrm_state = torch.load(knrm_state_file_path)
#         self.knrm_state['embeddings.weight'] = self.knrm_emb
#         self.knrm_vocab = json.load(open(knrm_vocab, 'r'))
#         self.glove_vocab, self.glove_emb = self._read_glove_file(glove_file_path) 
# # ================================================================

        
    def _read_glove_file(self, file_path: str) -> Tuple[Dict[str, int], torch.FloatTensor]:
        '''
        Reading GLOVE embeddings.
        '''
        glove_dict = {}
        with open(file_path, 'r') as f:
            for line in f: 
                line_split = line.strip().split()
                glove_dict[line_split[0]] = np.array(line_split[1:],dtype='float32')
            
        glove_vocab  = {k: v for v, k in enumerate(glove_dict.keys())}
        glove_matrix = torch.Tensor(list(glove_dict.values()))
            
        return glove_vocab, glove_matrix       
        
    def build_model(self) -> None:
        global is_model_ready 
        self.knrm_model = KNRM(self.knrm_state)
        is_model_ready = True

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

    def _text_to_tokens(self, text_string: str) -> List[str]:
        '''
        Translating text to list of tokens of fixed length (tex_max_len)
        '''
        token_list = self.simple_preproc(text_string)[:self.text_max_len]
        return token_list

    def _tokens_to_matrix(self, token_list: List[str], vocab: Dict[str, int], emb_matrix: torch.Tensor) -> np.ndarray:    
        '''
        An embedding matrix is collected for a token list. 
        '''
        d = emb_matrix.shape[1]    
        text_matrix = np.zeros((len(token_list), d))    
        for i, token in enumerate(token_list):
            if token in vocab:
                text_matrix[i] = emb_matrix[vocab[token]]
        return text_matrix

    def _tokenize_input_docs(self, raw_input_docs: Dict[str,str]) -> Dict[int, List[str]]:
        '''
        Translating input strings to list of tokens
        '''
        tokenized_input_docs = {}
        for key, text in raw_input_docs.items():
            tokenized_input_docs[int(key)] = self._text_to_tokens(raw_input_docs[key])
        return tokenized_input_docs
    
    def _tokens_to_vocab_indexes(self, token_list: List[str], vocab: Dict[str, int]) -> List[int]: 
        '''
        Converting a list of tokens to a list of token vocabulary indices.
        '''
        #text_tokens = tokenized_input_docs[text_id]
        vocab_ind_list = []
        for token in token_list: 
            if token in vocab: 
                vocab_ind_list.append(vocab[token])
            elif 'OOV' in vocab:
                vocab_ind_list.append(vocab['OOV'])
        return vocab_ind_list
    
    
    def prepare_faiss_index(self, input_docs: Dict[str,str], vocab_type: str = 'glove') -> int:
        '''
        Creating FAISS index based on the data obtained. 
        Return the number of elements in the index. 
        '''
        self.raw_input_docs = input_docs
        self.tokenized_input_docs = self._tokenize_input_docs(input_docs)
        self.faiss_vocab = vocab_type
        
        if vocab_type == 'glove':
            vocab_dict = self.glove_vocab
            emb_matrix = self.glove_emb
        else:
            vocab_dict == self.knrm_vocab
            emb_matrix == self.knrm_emb
            
        n_docs = len(input_docs)
        d = emb_matrix.shape[1]
            
        vectorized_input_docs = np.zeros((n_docs, d), dtype='float32')
        
        for i, key in enumerate(self.tokenized_input_docs):
            text_matrix = self._tokens_to_matrix(self.tokenized_input_docs[key], vocab_dict, emb_matrix)
            vectorized_input_docs[i] = text_matrix.sum(0)

        vectorized_input_docs = normalize(vectorized_input_docs)
        
        doc_inds = np.array(list(input_docs.keys()), dtype='int')

        index = faiss.index_factory(d, 'Flat', faiss.METRIC_INNER_PRODUCT)
        #index = faiss.IndexFlatL2(d) 
        index = faiss.IndexIDMap(index)
        index.add_with_ids(vectorized_input_docs, doc_inds)
        
        self.faiss_index = index
        
        global is_index_ready
        if index.ntotal > 0:
            is_index_ready = True
        
        return index.ntotal
    

    def get_closest_texts(self, tokenized_queries: List[List[str]], closest_text_num: int) -> np.ndarray[int]:
        '''
        Finding the closest points to queries in the FAISS index.
        '''
        n_docs = len(self.tokenized_input_docs)
        n_queries = len(tokenized_queries)
        
        if self.faiss_vocab == 'glove':
            vocab_dict = self.glove_vocab
            emb_matrix = self.glove_emb
        else:
            vocab_dict == self.knrm_vocab
            emb_matrix == self.knrm_emb
            
        d = emb_matrix.shape[1] 
        vectorized_queries = np.zeros((n_queries, d), dtype='float32')

        for i, query_tokens in enumerate(tokenized_queries):
            query_matrix = self._tokens_to_matrix(query_tokens, vocab_dict, emb_matrix)
            vectorized_queries[i] = query_matrix.sum(0)
            
        vectorized_queries = normalize(vectorized_queries)

        _, I = self.faiss_index.search(vectorized_queries, closest_text_num)

        return I

    
    def make_prediction(self, query_list: List[str]) -> Tuple[List[bool], List[List[Tuple[str, str]]]]: 
        '''
        Preliminary selection of candidates (FAISS) and their final ranking (KNRM). 
        '''
        self.knrm_model.eval()
        final_prediction_list = []
        
        # Check for the language. It must be English. 
        lang_check = [True if detect(q)=='en' else False for q in query_list]
        en_queries = list(compress(query_list, lang_check))
        
        if len(en_queries) == 0:
            return lang_check, [None]*len(query_list)
        
        tokenized_queries = [self._text_to_tokens(q) for q in en_queries] 
        # Finding the closest points in FAISS index: 
        closest_docs = self.get_closest_texts(tokenized_queries, closest_text_num = self.primary_candidats_num)

        iq = 0
        
        # Final ranking procedure
        for lang_flag in lang_check:
            
            if not lang_flag:
                final_prediction_list.append(None)
                continue
            
            query_tokens = tokenized_queries[iq]            
            closest_docs_inds = closest_docs[iq].flatten()           
            iq += 1
            
            inference_input_dict = {}
            text_id_preds = {}
            
            query_vocab_inds = self._tokens_to_vocab_indexes(query_tokens, self.knrm_vocab)
            inference_input_dict['query'] = torch.Tensor(query_vocab_inds).long().repeat(self.primary_candidats_num, 1)
                        
            batch_docs = []
            
            for text_id in closest_docs_inds:
                text_tokens = self.tokenized_input_docs[text_id]
                text_vocab_inds = self._tokens_to_vocab_indexes(text_tokens, self.knrm_vocab)
                
                batch_docs.append(torch.tensor(text_vocab_inds).long())
                
            # Padding to the length required
            inference_input_dict['document'] = pad_sequence(batch_docs, batch_first=True)
            
            predictions = self.knrm_model.predict(inference_input_dict)
           
            _, args = predictions.flatten().topk(self.topk, 0)
            topk_ids = closest_docs_inds[args]

            ranged_preds = [(str(i), self.raw_input_docs[str(i)]) for i in topk_ids]            
            final_prediction_list.append(ranged_preds)
            
        return lang_check, final_prediction_list

    
is_model_ready = False
is_index_ready = False

# ======= Web service implementation ========
app = Flask(__name__)

promt = Promt()
promt.build_model()
        
@app.route("/ping")
def ping():
    global is_model_ready
    if is_model_ready: 
        return jsonify(status='ok')
    
@app.route("/query", methods=['POST'])
def query():
    if not is_model_ready or not is_index_ready:
        return jsonify(status='FAISS is not initialized!')
    
    query_list = json.loads(request.get_json())['queries']
    lang_list, suggestion_list = promt.make_prediction(query_list)
    
    return jsonify(lang_check = lang_list, suggestions = suggestion_list)

@app.route("/update_index", methods=['POST'])
def update_index():
    input_docs = json.loads(request.get_json())['documents']
    ntotal = promt.prepare_faiss_index(input_docs)
    
    return jsonify(status = 'ok', index_size = ntotal)
    
    
