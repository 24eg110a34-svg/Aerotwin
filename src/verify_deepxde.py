import os

os.environ.setdefault("DDE_BACKEND", "pytorch")
import deepxde as dde
import numpy as np
import torch

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"DeepXDE {dde.__version__} | backend={dde.backend.backend_name} | torch={torch.__version__} | device={device}")

geom = dde.geometry.Interval(0, 1)
pde = lambda x, y: -dde.grad.hessian(y, x) - (np.pi**2) * torch.sin(np.pi * x)
bc = dde.icbc.DirichletBC(geom, lambda x: 0, lambda _, on_b: on_b)
data = dde.data.PDE(geom, pde, bc, num_domain=32, num_boundary=2)
net = dde.nn.FNN([1, 32, 32, 1], "tanh", "Glorot normal")
model = dde.Model(data, net)
model.compile("adam", lr=1e-3)
losshistory, _ = model.train(iterations=200, display_every=200)
pred = model.predict(np.array([[0.5]]))
print(f"Sanity check u(0.5)={pred[0, 0]:.4f} (exact=1.0000), final_loss={sum(losshistory.loss_train[-1]):.3e}")
