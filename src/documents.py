"""Dosimetry document generation and MNIST degradation.

Each document holds six workers with four two-digit quarterly doses, a
three-digit badge annual, a three-digit pocket duplicate, and a four-digit
collective total: 88 cells. Degradation follows Paper 1's transform, with
occlusion coverage drawn per document so documents differ in legibility.
"""
import random
import numpy as np
from dataclasses import dataclass, field
import config



@dataclass
class Field:
    name: str
    width: int                    # number of digit cells
    true_value: int

    @property
    def true_digits(self):
        s = str(self.true_value).zfill(self.width)
        return [int(ch) for ch in s]


@dataclass
class Document:
    skin: str
    doc_id: int
    fields: dict                  # name -> Field
    constraints: dict             # tier -> list of (addend_names, target_name)
    cells: list = field(default_factory=list)   # [(cell_id, field_name, pos)]

    def build_cells(self):
        self.cells = []
        cid = 0
        for name in self.fields:                 # insertion order = layout order
            for pos in range(self.fields[name].width):
                self.cells.append((cid, name, pos))
                cid += 1
        return self.cells

    def true_digit(self, cell_id):
        _, name, pos = self.cells[cell_id]
        return self.fields[name].true_digits[pos]

    def n_cells(self):
        return len(self.cells)

    def constraints_upto(self, tier):
        """Cumulative constraint list for a tier label like 'L2'."""
        out = []
        for t in ["L1", "L2", "L3"]:
            if t <= tier:
                out.extend(self.constraints.get(t, []))
        return out




def gen_dosimetry(rng, doc_id):
    P, Q = config.DOSI_PERSONS, config.DOSI_QUARTERS
    doses = rng.integers(0, config.DOSI_QUARTER_MAX + 1, size=(P, Q))
    annual = doses.sum(axis=1)
    collective = int(annual.sum())

    fields = {}
    for i in range(P):
        for q in range(Q):
            fields[f"d{i}_{q}"] = Field(f"d{i}_{q}", 2, int(doses[i, q]))
        fields[f"t{i}"] = Field(f"t{i}", 3, int(annual[i]))     # badge annual
        fields[f"r{i}"] = Field(f"r{i}", 3, int(annual[i]))     # pocket annual
    fields["coll"] = Field("coll", 4, collective)

    cons = {
        "L1": [([f"d{i}_{q}" for q in range(Q)], f"t{i}") for i in range(P)],
        "L2": [([f"t{i}" for i in range(P)], "coll")],
        "L3": [([f"t{i}"], f"r{i}") for i in range(P)] +
              [([f"r{i}" for i in range(P)], "coll")],
    }
    doc = Document("dosimetry", doc_id, fields, cons)
    doc.build_cells()
    return doc


GENERATORS = {"dosimetry": gen_dosimetry}


def generate(skin, n_docs, seed):
    rng = np.random.default_rng(seed)
    return [GENERATORS[skin](rng, i) for i in range(n_docs)]




class DegradationTransform:
    """Noise + random occlusion patch + Gaussian blur (Paper 1, unchanged)."""
    def __init__(self, noise_std, occlude_prob, occlude_coverage, blur_kernel):
        import torch
        import torchvision.transforms as T
        self.torch = torch
        self.noise_std = noise_std
        self.occlude_prob = occlude_prob
        self.occlude_coverage = occlude_coverage
        self.blur = T.GaussianBlur(kernel_size=blur_kernel, sigma=1.0)

    def __call__(self, img):
        torch = self.torch
        img = img + torch.randn_like(img) * self.noise_std
        img = img.clamp(0, 1)
        if random.random() < self.occlude_prob:
            h, w = img.shape[1], img.shape[2]
            ph = int(h * self.occlude_coverage)
            pw = int(w * self.occlude_coverage)
            top = random.randint(0, h - ph)
            left = random.randint(0, w - pw)
            img[:, top:top + ph, left:left + pw] = 0.0
        return self.blur(img)


def load_mnist_pools(data_dir="data/mnist"):
    """MNIST test-split images grouped by digit 0-9 (train split is the
    CNN's; documents draw from test, as in Paper 1)."""
    import torchvision
    import torchvision.transforms as T
    mnist = torchvision.datasets.MNIST(root=data_dir, train=False,
                                       download=True, transform=T.ToTensor())
    pools = {d: [] for d in range(10)}
    for img, label in mnist:
        pools[label].append(img)
    return pools


def render_document(doc, pools, degradation, seed):
    """One degraded image tensor per digit cell, in cell order."""
    random.seed(seed * 1_000_003 + doc.doc_id)
    images = []
    for cid in range(doc.n_cells()):
        t = doc.true_digit(cid)
        img = random.choice(pools[t]).clone()
        images.append(degradation(img))
    return images


