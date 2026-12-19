import numpy as np
import torch
from q4_text_donor import extract, save

data = np.load("scale_inputs.npz")
rows = data["rows"][np.r_[0:512, 8192:15872]]
x = extract(rows.tolist(), 128)[:, 2:].reshape(-1, 2048).double()
xm = x.mean(0)
x -= xm
g = x.T @ x
save("geo_gram.npz", gram=g.cpu().numpy(), xm=xm.cpu().numpy())
