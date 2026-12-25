"""Read split GGUF weights in place, keeping the large PLE table on disk."""
from pathlib import Path
import mmap
import struct
import numpy as np


class Part:
    def __init__(self, path):
        self.path = Path(path)
        self.file = self.path.open("rb")
        f = self.file
        def read(fmt):
            return struct.unpack("<" + fmt, f.read(struct.calcsize("<" + fmt)))
        def string():
            return f.read(read("Q")[0]).decode()
        scalar = {0:"B",1:"b",2:"H",3:"h",4:"I",5:"i",6:"f",7:"?",10:"Q",11:"q",12:"d"}
        def value(t):
            if t == 8: return string()
            if t == 9:
                typ, n = read("IQ")
                if typ == 8: return [string() for _ in range(n)]
                return read(str(n) + scalar[typ])
            return read(scalar[t])[0]
        magic, version, count, nmeta = read("4sIQQ")
        if (magic, version) != (b"GGUF",3): raise ValueError(f"Invalid GGUF: {path}")
        self.meta = {}
        for _ in range(nmeta):
            key = string()
            self.meta[key] = value(read("I")[0])
        self.tensors = {}
        for _ in range(count):
            name = string()
            shape = read(str(read("I")[0]) + "Q")
            dtype, offset = read("IQ")
            self.tensors[name] = (shape, dtype, offset)
        align = self.meta.get("general.alignment",32)
        self.start = (f.tell()+align-1)//align*align
        self.data = mmap.mmap(f.fileno(),0,access=mmap.ACCESS_COPY)


def inspect_checkpoint(paths):
    parts = [Part(path) for path in sorted(paths)]
    try:
        tensors = {}
        for index, part in enumerate(parts):
            if part.meta.get("split.no") != index or part.meta.get("split.count") != len(parts):
                raise ValueError(f"Incomplete or unordered checkpoint at {part.path}")
            for name, (shape, dtype, offset) in part.tensors.items():
                if name in tensors or part.start + offset >= len(part.data):
                    raise ValueError(f"Invalid tensor descriptor: {name}")
                tensors[name] = dict(part=index, shape=shape, dtype=dtype,
                                     offset=part.start + offset)
        for layer in range(48):
            if tensors[f"blk.{layer}.ffn_gate_exps.weight"]["shape"] != (2560, 640, 512):
                raise ValueError(f"Unexpected expert geometry in layer {layer}")
        return dict(parts=[str(part.path.resolve()) for part in parts], tensors=tensors)
    finally:
        for part in parts:
            part.data.close()
            part.file.close()


if __name__ == "__main__":
    import argparse
    import json
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parts", nargs="+", type=Path)
    args = parser.parse_args()
    print(json.dumps(inspect_checkpoint(args.parts), indent=2))
