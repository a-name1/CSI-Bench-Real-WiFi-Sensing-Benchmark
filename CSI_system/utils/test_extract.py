import numpy as np
data = np.load("/root/csi_cache/AmazonEchoShow8.npz")
print(data['X'].shape) # 预期: (845, 1000, 3)
print(data['y'].shape) # 预期: (845,)