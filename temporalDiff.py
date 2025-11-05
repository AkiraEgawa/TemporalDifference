import json

fileName = "grid.json"

alpha = 1.0 # This will stay as 1.0 for now ig
gamma = 1.0 # no depreciation for now

with open(fileName) as f:
    data = json.load(f)

# Declare V as a dictionary
V = {}

# Initialize V with each state to 0
for exp in data["experiences"]:
    V[tuple(exp["state"])] = 0
    V[tuple(exp["next_state"])]=0

for exp in data["experiences"]:
    s, a, r, s_next = tuple(exp["state"]), exp["action"], exp["reward"], tuple(exp["next_state"])
    # Compute sample target r_i + \gamma V^\pi(s_next)
    target = r + gamma * V[s_next]
    # Compute TD error: target - V[s]
    delta = target - V[s]
    # Update
    V[s] += alpha * delta

print(data)

for s, val in V.items():
    print(f"{s}: {val:.2f}")