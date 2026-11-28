import sys
sys.path.insert(0, r"D:\projet_dl\src")
from food101.config import load_config

expected = {
    "E2": "b519db3e5a383b08548338cd378733d9dd64c387df21c5aa287bdaee6898e76f",
    "E3": "63bf0c675b530d4a5ca78195cf3bc837638f637dea900cf7452895607dd469f3",
    "E4_L3": "abb4744fc9d98bbe8794178e1afbc4c1e6d2d823a23ac0b37c3f8fdf7c8cf70a",
    "E5": "1fcb6b1dfd70743592638e86f9708566bba1cbd6d3f8722110889b77f614e87c",
    "E6_L3": "d6dc9adc2210e163e6acca9919f464e6ba2907e66cee261969f5f52dbb2771ae",
}
budget = {"E2": 50, "E3": 30, "E4_L3": 30, "E5": 30, "E6_L3": 30}
allok = True
for n in ["E2", "E3", "E4_L3", "E5", "E6_L3"]:
    c = load_config("D:/projet_dl/configs/%s.yaml" % n)
    ok = (c["_hash"] == expected[n] and c["experiment"]["official"]
          and c["train"]["max_epochs"] == budget[n])
    allok = allok and ok
    print("%s: hash_match=%s official=%s max_epochs=%s %s"
          % (n, c["_hash"] == expected[n], c["experiment"]["official"],
             c["train"]["max_epochs"], "OK" if ok else "MISMATCH"))
print("ALL CONFIGS OK:", allok)

import torch
print("torch", torch.__version__, "cuda", torch.cuda.is_available())
if torch.cuda.is_available():
    print("device", torch.cuda.get_device_name(0), "sm", torch.cuda.get_device_capability(0))
    x = torch.ones(1, device="cuda")
    print("cuda probe ok", float(x + 1))