"""Change one setting. Compare halfway validation accuracy after eight epochs."""
import json
from argparse import Namespace

import torch
from train import HERE, prepare, train

if __name__ == "__main__":
    torch.set_num_threads(4)
    output = HERE / "rates"
    output.mkdir(exist_ok=True)
    data = prepare(1000, output)
    results = {}
    for rate in (0.0005, 0.002, 0.005):
        print(f"Learning rate {rate}", flush=True)
        args = Namespace(seed=7, epochs=8, lr=rate, test=False)
        folder = output / str(rate)
        folder.mkdir(exist_ok=True)
        results[str(rate)] = train("partial", data, args, folder)["history"]
        (output / "validation.json").write_text(json.dumps(results, indent=2))
    for rate, history in results.items():
        print(rate, f"{history[-1]['validation']['50%']['top1']:.1%}")
