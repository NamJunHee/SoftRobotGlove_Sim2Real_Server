import torch
import time
import sys
sys.path.append('/home/junhee/Sim2Real_Intentions')
from models.slowfast_lateral import SlowFast_DualDepth_TrueOriginal

device = torch.device('cuda:2')
model = SlowFast_DualDepth_TrueOriginal(in_channels=1, beta_inv=8, num_classes=3)
model.to(device)
model.eval()

dfast = torch.randn(1, 16, 1, 224, 224).to(device)
dslow = torch.randn(1, 8, 1, 224, 224).to(device)

with torch.no_grad():
    for _ in range(50):
        model(dfast, dslow)

num_runs = 200
torch.cuda.synchronize()
start_time = time.time()
with torch.no_grad():
    for _ in range(num_runs):
        model(dfast, dslow)
torch.cuda.synchronize()
end_time = time.time()

avg_time_ms = ((end_time - start_time) / num_runs) * 1000
fps = 1000 / avg_time_ms

print(f"M2B-Net Inference Latency: {avg_time_ms:.2f} ms per forward pass")
print(f"M2B-Net Throughput: {fps:.2f} FPS")
