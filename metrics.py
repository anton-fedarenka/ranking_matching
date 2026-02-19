from math import log2
import torch


def num_swapped_pairs(ys_true: torch.Tensor, ys_pred: torch.Tensor) -> int:
    '''
    Function to calculate the number of incorrectly ordered pairs 
    (correct order is from the largest value in ys_true to the smallest) 
    or permuted pairs.
    --------------------------------
    ys_true: int values of true relevance level
    ys_pred: float values of model relevance predictions
    '''    
    _, ind_pred = ys_pred.sort(descending=True)
    
    ys = ys_true[ind_pred]
    num_pairs = 0
    
    for i in range(len(ys)):
        for j in range(i + 1, len(ys)):
            if ys[i] < ys[j]:
                num_pairs += 1
                
    return num_pairs


def compute_gain(y_value: float, gain_scheme: str) -> float:
    '''
    A helper function for calculating DCG and NDCG, which calculates the Gain metric. 
    ----------------------------
    y_value: level of relevance
    gaiin_scheme: an additional argument specifying the Gain calculation scheme (const or exp2).
    '''
    if gain_scheme == 'exp2':
        return 2**y_value - 1
    elif gain_scheme == 'const':
        return y_value
    else:
        raise Exception(f'Wrong gain_scheme format: {gain_scheme}')


def dcg(ys_true: torch.Tensor, ys_pred: torch.Tensor, gain_scheme: str) -> float:
    '''
    Function for Discounted Cumulative Gain (DCG) calculation
    --------------------
    ys_true: true relevance values
    ys_pred: model predictions
    gain_scheme: Gain calculation scheme (const or exp2)
    '''    
    if len(ys_true) != len(ys_pred):
        raise Exception(f'y_true and y_pred must be the same length')
        
    val_pred, ind_pred = torch.sort(ys_pred, descending=True)
    
    n = len(ys_true)
    cumsum = 0
        
    for i in range(n):
        k = ind_pred[i]
        cumsum += compute_gain(ys_true[k].item(),gain_scheme)/log2(i+2)
        
    return cumsum


def ndcg(ys_true: torch.Tensor, ys_pred: torch.Tensor, gain_scheme: str = 'const') -> float:
    '''
    Function for Normalized Discounted Cumulative Gain (NDCG) calculation
    --------------------
    ys_true: true relevance values
    ys_pred: model predictions
    gain_scheme: Gain calculation scheme (const or exp2)
    ''' 
    if len(ys_true) != len(ys_pred):
        raise Exception(f'y_true and y_pred must be the same length')
        
    val_true, ind_true = torch.sort(ys_true, descending=True)
    val_pred, ind_pred = torch.sort(ys_pred, descending=True)
    
    n = len(ys_true)
    cumsum = 0
    ideal_sum = 0
        
    for i in range(n):
        k = ind_pred[i]
        cumsum += compute_gain(ys_true[k].item(),gain_scheme)/log2(i+2)
        ideal_sum += compute_gain(val_true[i].item(), gain_scheme)/log2(i+2)
        
    return cumsum/ideal_sum 


def precission_at_k(ys_true: torch.Tensor, ys_pred: torch.Tensor, k: int) -> float:
    '''
    Non-standard implementation of the function of precision at k.
    It return -1 if there are no relevant documents (units) among the labels.
    
    '''
    
    n = min(k, len(ys_true))
    n_rel = int(ys_true.sum())
    
    if n_rel == 0:
        return -1
    
    _, ind_pred = torch.sort(ys_pred, descending=True)
    denominator = min(n, n_rel)
    numenator = ys_true[ind_pred[:n]].sum().item()
    return numenator/denominator


def reciprocal_rank(ys_true: torch.Tensor, ys_pred: torch.Tensor) -> float:
    """
    ys_true: can contain zeros and only single one
    """

    if ys_true.sum() < 1: 
        return 0
    
    val_pred, ind_pred = ys_pred.sort(descending=True)

    rank = (ys_true[ind_pred] > 0).nonzero().item() + 1

    return 1/rank
    

def p_found(ys_true: torch.Tensor, ys_pred: torch.Tensor, p_break: float = 0.15 ) -> float:
    """
    p-found by Yandex
    -------------
    p_break: the probability of stopping viewing the list of documents in the search results
    ys_true: the probability of satisfying the user's request (normalized from 0 to 1)
    """
    _, ind_pred = ys_pred.sort(descending=True)
    
    p_look = 1
    p_rel = ys_true[ind_pred[0]].item()
    pfound = p_look * p_rel
    
    i = 1
    
    while p_look > 0 and i < len(ind_pred):        
        
        p_look = p_look * (1 - p_rel) * (1 - p_break)
        p_rel = ys_true[ind_pred[i]].item()
        
        pfound += p_look * p_rel
        i += 1

    return pfound


def average_precision(ys_true: torch.Tensor, ys_pred: torch.Tensor) -> float:
    '''
    average precison for binary markup
    ys_true contains 0 and 1 only
    '''
    
    total = ys_true.sum().item()
    
    if total < 1:
        return -1
        
    _, ind_pred = ys_pred.sort(descending=True)
    
    pcount = 0
    precision = 0
    
    for i in range(len(ys_pred)):
        val = ys_true[ind_pred[i]].item()
        pcount += val
        precision += val * pcount/(i+1)

    return precision/total
