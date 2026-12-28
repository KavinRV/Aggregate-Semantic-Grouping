#!/bin/bash
# Figure 2, tokens grouped with "father" at a few selected subspaces
python inspect_clusters.py --model_name google-bert/bert-base-multilingual-cased --token father --subspaces 0 1 2 7 12 16 --num_subspaces 48 --num_clusters 8192 --metric l2
