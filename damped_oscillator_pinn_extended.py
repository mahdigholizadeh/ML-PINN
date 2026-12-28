# -*- coding: utf-8 -*-
"""
Created on Sat May 16 22:13:18 2026

@author: mahdi
"""
# -*- coding: utf-8 -*-
"""
Created on Sat May 16 22:10:52 2026

@author: mahdi
"""
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt

# Set random seed for reproducibility
torch.manual_seed(42)
np.random.seed(42)

# Device configuration
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# -------------------------------
# 1. Define the neural network
# -------------------------------
class PINN(nn.Module):
    def __init__(self, layers):
        super(PINN, self).__init__()
        self.net = nn.ModuleList()
        for i in range(len(layers)-1):
            self.net.append(nn.Linear(layers[i], layers[i+1]))
            if i < len(layers)-2:  # No activation after the last layer
                self.net.append(nn.Tanh())
    
    def forward(self, t):
        # t shape: (N, 1)
        x = t
        for layer in self.net:
            x = layer(x)
        return x

# Network architecture: input (t) -> hidden (20,20,20) -> output (y)
layers = [1, 40, 40, 40, 1]
model = PINN(layers).to(device)

# -------------------------------
# 2. Prepare training data
# -------------------------------
N_col = 4000   # Collocation points inside domain
N_ic = 1       # Points for initial conditions (t=0)

# Collocation points for ODE residual (t in [0, 10])
t_col = torch.rand(N_col, 1, device=device) * 10.0   # shape (N_col,1)
t_col.requires_grad = True

# Points for initial conditions: t = 0 (multiple copies to balance loss, or use one)
t_ic = torch.zeros(N_ic, 1, device=device)
t_ic.requires_grad = False   # No grad needed for t_ic? We'll need gradient for dy/dt at t=0, so set requires_grad=True later.

# Actually, to compute dy/dt at t=0 we need gradient. So we create a separate tensor for IC that requires grad.
t_ic_grad = torch.zeros(N_ic, 1, device=device, requires_grad=True)

# Exact solution for comparison
def exact_solution(t):
    # y(t) = exp(-0.5 t) * (2 cos(3t) + 3 sin(3t))
    return np.exp(-0.5 * t) * (2 * np.cos(3 * t) + 3 * np.sin(3 * t))

# -------------------------------
# 3. Define loss functions
# -------------------------------
def compute_loss(model, t_col, t_ic_grad):
    # ODE residual loss
    y_col = model(t_col)
    # First derivative dy/dt
    dy_dt = torch.autograd.grad(
        y_col, t_col,
        grad_outputs=torch.ones_like(y_col),
        create_graph=True,
        retain_graph=True
    )[0]
    # Second derivative d2y/dt2
    d2y_dt2 = torch.autograd.grad(
        dy_dt, t_col,
        grad_outputs=torch.ones_like(dy_dt),
        create_graph=True,
        retain_graph=True
    )[0]
    # ODE: d2y/dt2 + dy/dt + 9.25*y = 0
    residual = d2y_dt2 + dy_dt + 9.25 * y_col
    loss_ode = torch.mean(residual**2)
    
    # Initial condition losses
    y_ic = model(t_ic_grad)
    # Compute dy/dt at t=0
    dy_dt_ic = torch.autograd.grad(
        y_ic, t_ic_grad,
        grad_outputs=torch.ones_like(y_ic),
        create_graph=True
    )[0]
    
    loss_ic_y = torch.mean((y_ic - 2.0)**2)
    loss_ic_dy = torch.mean((dy_dt_ic - 8.0)**2)
    
    # Total loss
    total_loss = loss_ode + loss_ic_y + loss_ic_dy
    return total_loss, loss_ode, loss_ic_y, loss_ic_dy

# -------------------------------
# 4. Training setup
# -------------------------------
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=2000, gamma=0.7)

epochs = 10000
loss_history = []
ode_loss_history = []
ic_loss_history = []

print("Training started...")
for epoch in range(epochs):
    optimizer.zero_grad()
    
    # Every few epochs, resample collocation points to avoid overfitting
    if epoch % 500 == 0:
        t_col = torch.rand(N_col, 1, device=device) * 10.0
        t_col.requires_grad = True
    
    total_loss, loss_ode, loss_ic_y, loss_ic_dy = compute_loss(model, t_col, t_ic_grad)
    
    total_loss.backward()
    optimizer.step()
    scheduler.step()
    
    loss_history.append(total_loss.item())
    ode_loss_history.append(loss_ode.item())
    ic_loss_history.append((loss_ic_y + loss_ic_dy).item())
    
    if epoch % 100 == 0:
        print(f"Epoch {epoch:5d} | Total Loss: {total_loss.item():.5e} | "
              f"ODE Loss: {loss_ode.item():.5e} | IC Loss: {(loss_ic_y+loss_ic_dy).item():.5e}")

print("Training finished.")

# -------------------------------
# 5. Plot loss history
# -------------------------------
plt.figure(figsize=(10, 4))
plt.semilogy(loss_history, label='Total Loss')
plt.semilogy(ode_loss_history, label='ODE Loss', alpha=0.7)
plt.semilogy(ic_loss_history, label='IC Loss', alpha=0.7)
plt.xlabel('Epoch')
plt.ylabel('Loss (log scale)')
plt.legend()
plt.title('PINN Training Loss')
plt.grid(True, which="both", ls="--")
plt.tight_layout()
plt.show()

# -------------------------------
# 6. Evaluate and plot final solution
# -------------------------------
model.eval()
t_test = torch.linspace(0, 10, 400, device=device).reshape(-1, 1)
with torch.no_grad():
    y_pred = model(t_test).cpu().numpy().flatten()

t_np = t_test.cpu().numpy().flatten()
y_exact = exact_solution(t_np)

plt.figure(figsize=(8, 5))
plt.plot(t_np, y_exact, 'k-', linewidth=2, label='Exact Solution')
plt.plot(t_np, y_pred, 'r--', linewidth=2, label='PINN Prediction')
plt.xlabel('t', fontsize=12)
plt.ylabel('y(t)', fontsize=12)
plt.title('Solution of $\\frac{d^2y}{dt^2} + \\frac{dy}{dt} + 9.25y = 0$', fontsize=14)
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# Optional: print final L2 error
error = np.mean((y_pred - y_exact)**2)
print(f"\nMSE between PINN and exact solution: {error:.5e}")

