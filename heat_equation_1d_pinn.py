# -*- coding: utf-8 -*-
"""
Spyder Editor

This is a temporary script file.
"""
import torch
import torch.nn as nn
import numpy as np

# Define network
class PINN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2, 20), nn.Tanh(),
            nn.Linear(20, 20), nn.Tanh(),
            nn.Linear(20, 20), nn.Tanh(),
            nn.Linear(20, 20), nn.Tanh(),
            nn.Linear(20, 1)
        )
    def forward(self, x, t):
        return self.net(torch.cat([x, t], dim=1))

# Compute derivatives via AD
def grad_u(model, x, t, order=1):
    u = model(x, t)
    u_x = torch.autograd.grad(u, x, grad_outputs=torch.ones_like(u), create_graph=True)[0]
    if order == 1: return u_x
    u_xx = torch.autograd.grad(u_x, x, grad_outputs=torch.ones_like(u_x), create_graph=True)[0]
    return u_xx

# Training loop
model = PINN()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

# Sample collocation points
N_pde = 2000
x_pde = torch.rand(N_pde, 1, requires_grad=True)
t_pde = torch.rand(N_pde, 1, requires_grad=True)

N_ic = 200
x_ic = torch.rand(N_ic, 1)
t_ic = torch.zeros(N_ic, 1)
u_ic = torch.sin(np.pi * x_ic)

N_bc = 200
t_bc = torch.rand(N_bc, 1)
x_left = torch.zeros(N_bc, 1)
x_right = torch.ones(N_bc, 1)

for epoch in range(5000):
    optimizer.zero_grad()
    
    # PDE loss
    u = model(x_pde, t_pde)
    u_t = torch.autograd.grad(u, t_pde, grad_outputs=torch.ones_like(u), create_graph=True)[0]
    u_xx = grad_u(model, x_pde, t_pde, order=2)
    loss_pde = torch.mean((u_t - u_xx)**2)
    
    # IC loss
    u_ic_pred = model(x_ic, t_ic)
    loss_ic = torch.mean((u_ic_pred - u_ic)**2)
    
    # BC loss
    u_left = model(x_left, t_bc)
    u_right = model(x_right, t_bc)
    loss_bc = torch.mean(u_left**2) + torch.mean(u_right**2)
    
    loss = loss_pde + loss_ic + loss_bc
    loss.backward()
    optimizer.step()
    
    if epoch % 1000 == 0:
        print(f'Epoch {epoch}, Loss: {loss.item():.3e}')
