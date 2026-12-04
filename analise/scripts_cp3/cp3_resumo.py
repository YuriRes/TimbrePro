import json
r = json.load(open("results/cp3.json", encoding="utf-8"))
def show(o, pre="", depth=0):
    if isinstance(o, dict):
        for k, v in o.items():
            if isinstance(v, (dict, list)) and depth < 3:
                print(f"{pre}{k}:")
                show(v, pre + "  ", depth + 1)
            elif isinstance(v, (dict, list)):
                print(f"{pre}{k}: {json.dumps(v, ensure_ascii=False)[:300]}")
            else:
                print(f"{pre}{k}: {round(v, 3) if isinstance(v, float) else v}")
    elif isinstance(o, list):
        print(pre + json.dumps(o, ensure_ascii=False)[:300])
show(r)
