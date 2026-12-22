# Cosine similarity

How can a search system rank documents when the query and each document are represented by vectors? These short Python examples go from basic vector math to a ranked search result.

## Try it offline

With Python and NumPy installed, run these commands from the repository root.

```sh
python 001/04_offline_cosine_search.py
python 001/06_tiny_tests.py
```

The [search example](001/04_offline_cosine_search.py) prints document names in descending order of similarity. Multiply the query by 10 and rerun it. The scores should stay the same because the direction has not changed.

## Learn the math

Start with [vector operations](001/01_basic_vector_math.py), then compare [cosine similarity](001/02_cosine_similarity.py) with a [dot product after normalization](001/03_normalization_vs_dot.py). The [small tests](001/06_tiny_tests.py) check cases such as parallel and perpendicular vectors.

The optional [OpenAI embeddings demo](001/05_embeddings_demo_openai.py) uses text instead of hand-written vectors. It requires the OpenAI Python package, API access and a separate `configs/env_config.py` outside this repository.
