# Architecture figure

The main README uses the matching light or dark SVG for the GitHub theme.
`architecture.png` is the light preview. The figure depicts inference for one
consumer: one shared model and exactly one task-specific correction.

Rebuild from the repository root with the optional figure environment:

```bash
python -m pip install -r shared_residual/figures/requirements.txt
python shared_residual/figures/render_architecture.py
```

The renderer uses fixed architecture labels only and reads no data or models.
