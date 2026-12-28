# Adapted from nanopq (https://github.com/matsui528/nanopq, licenses/nanopq.txt), with faiss k-means and a shared codebook option
import faiss
import numpy as np
from tqdm import tqdm


class PQ(object):
    def __init__(self, M, Ks=256, metric="l2", verbose=False, shared=False):
        assert 0 < Ks <= 2**32
        assert metric in ["l2", "dot", "cos"]
        self.M, self.Ks, self.metric, self.verbose = M, Ks, metric, verbose
        self.code_dtype = (
            np.uint8 if Ks <= 2**8 else (np.uint16 if Ks <= 2**16 else np.uint32)
        )
        self.codewords = None
        self.Ds = None
        # number of codebooks: M, or 1 when shared
        self.M2 = (self.M - 1)*int(not shared) + 1
        # runs on the GPU only when faiss-gpu is installed
        self.gpu = faiss.get_num_gpus() > 0

    def _build_index(self, vecs_sub):
        if self.metric == "cos":
            faiss.normalize_L2(vecs_sub)
        index = faiss.IndexFlatL2(self.Ds) if self.metric == "l2" else faiss.IndexFlatIP(self.Ds)
        return faiss.index_cpu_to_all_gpus(index) if self.gpu else index

    def fit(self, vecs, iter=20, seed=123):
        assert vecs.dtype == np.float32
        assert vecs.ndim == 2
        N, D = vecs.shape
        assert self.Ks < N, "The number of training vectors should be more than Ks"
        assert D % self.M == 0, f"Input dimension ({D}) must be divisible by M ({self.M})"
        self.Ds = D // self.M

        # [m][ks][ds]: m-th subspace, ks-the codeword, ds-th dim
        self.codewords = np.zeros((self.M2, self.Ks, self.Ds), dtype=np.float32)

        for m in tqdm(range(self.M2), desc="Training the codebooks"):
            if self.M2 == self.M:
                vecs_sub = np.array(vecs[:, m * self.Ds: (m + 1) * self.Ds], order="C")
            else:
                vecs_sub = np.array(vecs.reshape(-1, self.Ds), order="C")

            if self.metric == "cos":
                faiss.normalize_L2(vecs_sub)

            kmeans = faiss.Kmeans(self.Ds, self.Ks, niter=iter, seed=seed, verbose=self.verbose, gpu=self.gpu)
            kmeans.train(vecs_sub)
            self.codewords[m] = kmeans.centroids.reshape(self.Ks, self.Ds)

        return self

    def encode(self, vecs):
        assert vecs.dtype == np.float32
        assert vecs.ndim == 2
        N, D = vecs.shape
        assert D == self.Ds * self.M, "Input dimension must be Ds * M"

        # codes[n][m]: code of n-th vec, m-th subspace
        codes = np.empty((N, self.M), dtype=self.code_dtype)

        for m in tqdm(range(self.M), desc="Encoding the subspaces"):
            vecs_sub = np.array(vecs[:, m * self.Ds: (m + 1) * self.Ds], order="C")
            index = self._build_index(vecs_sub)
            index.add(self.codewords[m * int(self.M2 == self.M)])
            _, nearest_centroids = index.search(vecs_sub, 1)
            codes[:, m] = nearest_centroids.flatten()

        return codes

    def decode(self, codes):
        assert codes.ndim == 2
        N, M = codes.shape
        assert M == self.M
        assert codes.dtype == self.code_dtype

        vecs = np.empty((N, self.Ds * self.M), dtype=np.float32)
        for m in range(self.M):
            vecs[:, m * self.Ds: (m + 1) * self.Ds] = self.codewords[m * int(self.M2 == self.M)][codes[:, m], :]

        return vecs
