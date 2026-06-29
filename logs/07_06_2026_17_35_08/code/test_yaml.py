import yaml
with open("configs/test_data.yml", "r") as f:
    cfg = yaml.load(f, Loader=yaml.FullLoader)
print("Keys in test_data.yml:", [k for k in cfg.keys() if str(k).startswith('24_06')])
