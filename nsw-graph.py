from collections import OrderedDict, defaultdict
from typing import Callable, Tuple, Dict, List

import numpy as np
from tqdm.auto import tqdm


def distance(pointA: np.ndarray, documents: np.ndarray) -> np.ndarray:
    '''
    Calculating Euclidean distances (l2) from a query pointA to all objects in a set of documents.
    '''
    return np.sqrt(np.sum((documents - pointA)**2, axis=1)).reshape(-1,1)


def create_sw_graph(
        data: np.ndarray,
        num_candidates_for_choice_long: int = 10,
        num_edges_long: int = 5,
        num_candidates_for_choice_short: int = 10,
        num_edges_short: int = 5,
        use_sampling: bool = False,
        sampling_share: float = 0.05,
        dist_f: Callable = distance
    ) -> Dict[int, List[int]]:
    '''
    Creating a graph of relationships in a document set
    ---------------------
    num_candidates_for_choice_long — the number of candidates that are the most distant objects from which 
    num_edges_long pieces are randomly selected to construct the edges of the graph.
    num_candidates_for_choice_short, num_edges_short — similar parameters for short edges.
    use_sampling, sampling_share — sampling flag and partition for large samples. This functionality is not yet implemented.
    ---------------------
    The function returns a dictionary, where the key is the index of a point (and the number of keys is equal to the number of points N), 
    and the value is a list of indices of points that form connections in the form of edges (long and short together, without separation).  
    '''        
    data_length = data.shape[0]    
    graph_dict = defaultdict(list)
    
    for i in range(data_length):
        dists = dist_f(data[i,:], data).flatten()
        sorted_args = np.argsort(dists)[1:]
        
        short_candidates = sorted_args[:num_candidates_for_choice_short]
        long_candidates  = sorted_args[-num_candidates_for_choice_long:]
        
        short_args = np.random.choice(short_candidates, size=num_edges_short, replace=False)
        long_args  = np.random.choice(long_candidates, size=num_edges_long,  replace=False)
        
        graph_dict[i] = np.concatenate([short_args, long_args]).tolist()
        
    return graph_dict


def insert_in_list(list_sorted, point, search_k):

    item = 1
    lo = 0
    hi = min(len(list_sorted), search_k)

    if hi >= search_k and point[item] > list_sorted[search_k-1][item]: 
        return list_sorted, False         
    if (hi == 0) or (hi > 0 and point[item] < list_sorted[0][item]):
        list_sorted.insert(lo, point)
        return list_sorted, True

    while lo < hi:
        mid = (lo+hi)//2
        if point[item] > list_sorted[mid][item]:
            lo = mid + 1
        elif point[item] < list_sorted[mid][item]:
            hi = mid
        else: 
            lo = mid 
            break
 
    list_sorted.insert(lo, point)
 
    return list_sorted, False

"""
Note: 

This algorithm differs from the original greedy version.
The original greedy version of the algorithm searches for the closest element to the query point. 
That is, among the points directly connected to the starting point, 
the element with the minimum distance to the query point is searched for. 
The search then continues in the tree from the point with the minimum distance 
until there are points in the child branches that reduce the minimum distance to the query point. 
The algorithm then explores the branches of the graph extending from these minimum points. 
If the minimum distance remains unchanged at the next step, 
the search in this direction stops and a new starting point is generated.

My algorithm works differently: depth-first search continues for those points that occupy position zero in the overall sorted list, 
i.e., decrease the minimum distance to the query point among the already selected candidates. 
Depth-first search again continues as long as such points continue to appear. 
However, in this case, the algorithm significantly more frequently visits subtrees at the initial stage, 
while the output array is empty or almost empty, and any (or almost any) point is the closest. 
Gradually, as the number of points examined increases, occupying first (zero) position in the list becomes increasingly difficult, 
and the algorithm almost never visits subtrees, but places points in the desired positions 
if their distances fall within the search_k closest ones.
"""

def nsw(query_point: np.ndarray, all_documents: np.ndarray, 
        graph_edges: Dict[int, List[int]],
        search_k: int = 10, num_start_points: int = 5,
        dist_f: Callable = distance) -> np.ndarray:  

    '''
    Imlements graph navigaiton. 
    ------------
    query_point — the target point to search for nearest neighbors in the SW-graph;
    graph_edges — the result of create_sw_graph function;
    search_k — the number of the closest neighbors to return;
    num_start_points — the number of randomly selected starting points for calculations;
    dist_f — distance function.
    ------------
    The function returns a list of search_k indices of the objects closest to query_point among all_documents.  
    '''
        
    def step_into_graph(point, k_closest):
        nonlocal visited_points
          
        edge_points = graph_edges[point]        
        
        for p in edge_points:
            if p in visited_points:
                continue
            visited_points.add(p)
            dist = dist_f(query_point, all_documents[p,:].reshape(1,-1))[0][0]
            k_closest, flag = insert_in_list(k_closest, (p, dist), search_k)
            if flag:
                k_closest = step_into_graph(p, k_closest)
    
        return k_closest

    # ================= end subfunction step_into_graph =======================

    not_visited_points = list(graph_edges.keys())
    visited_points = set([])
    
    k_closest = []

    n_starts = 0
   
    while (n_starts < num_start_points or len(k_closest) < search_k) and len(not_visited_points) != 0:
        start_point = not_visited_points.pop(np.random.randint(len(not_visited_points)))  

        if start_point in visited_points:
            continue
            
        visited_points.add(start_point)
         
        dist = dist_f(query_point, all_documents[start_point,:].reshape(1,-1))[0][0]
        k_closest, _ = insert_in_list(k_closest, (start_point, dist), search_k)
        k_closest = step_into_graph(start_point, k_closest)
        n_starts += 1
        
    closest_points = np.array([ip[0] for ip in k_closest[:search_k]])

    return  closest_points
    
