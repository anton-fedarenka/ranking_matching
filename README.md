*The project was completed as part of the [HardML](https://karpov.courses/ml-hard) course by
[karpov.courses](https://karpov.courses/). The project, as well as the entire course, was
successfully completed with the highest grade
([certificate](https://lab.karpov.courses/certificate/d22be6be-aa1f-4f8a-a6f0-8dc4546b11de/en/)).*

# Ranking and matching module
Some of the tasks completed as a part of "Ranking and matching" module of [HardML](https://karpov.courses/ml-hard) course by [karpov.courses](https://karpov.courses/).


## Content
* ***metrics.py*** implements the main metrics for ranking system performace evaluation
* ***listNet.py*** implements ListNet document ranking architecture, a listwise approach to soving ranking problems.
* ***lambdaboost.py*** implements gradient boosting based on lambda values, i.e., gradient boosting for the ranking problem. 
It is an analogy of the well-known lambdaMART algorithm 
[[1](https://link.springer.com/article/10.1007/s10791-009-9112-1), 
[2](https://www.microsoft.com/en-us/research/wp-content/uploads/2016/02/MSR-TR-2010-82.pdf)].
* ***knrm.py*** implements K-NRM (Kernel Neural Ranking Model) architecture. 
The resulting model was applied to the problem of finding the most similar questions, 
from a set of question pairs on the Quora website (Quora Question Pairs 
([QQP](https://dl.fbaipublicfiles.com/glue/data/QQP-clean.zip)) dataset from [GLUE](https://gluebenchmark.com/tasks/) benchmark).\
Please note that the dataset's labeling indicates whether one question is a duplicate of another. 
This is a binary classification task. Questions that were as similar as possible were selected as candidates, after which labeling was performed.
The current work does not address the problem of identifying duplicates, but rather finding the most similar (i.e., relevant) 
questions that can satisfy the user even at the formulation stage. 
This can be thought of as a suggestion system located under the "maybe these questions will help you" banner.
* ***nsw-graph.py*** implements the construction of a SW-graph (Small World) and an algorithm for navigating through it to find points that are most similar to a query point, i.e. Navigable Small World (NSW) algorithm.
* ***final-project.py***. The final project involves developing a service based on ranking models.
The project implements a system of suggestions for similar questions based on Quora data. 
Searches are performed solely by the main question title, without additional details.
The system is represented by a microservice based on Flask.