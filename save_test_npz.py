import numpy as np

n = 100                # number of samples
k = 10                 # number of classes

# simulated ground truth (class indices 0..9)
y_true = np.random.randint(0, k, size=(n,))

# simulated model probabilities (n_samples, n_classes)
probs_eff = np.random.rand(n, k)
probs_eff = probs_eff / probs_eff.sum(axis=1, keepdims=True)

probs_res = np.random.rand(n, k)
probs_res = probs_res / probs_res.sum(axis=1, keepdims=True)

probs_v2 = np.random.rand(n, k)
probs_v2 = probs_v2 / probs_v2.sum(axis=1, keepdims=True)

np.savez("test_eval.npz", y_true=y_true, probs_eff=probs_eff, probs_res=probs_res, probs_v2=probs_v2)
print("Saved test_eval.npz")
