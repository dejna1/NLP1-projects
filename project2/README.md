# Natural Language Processing 1 - Project 2

## Authors: Daniella Alves, Lam Anh Nguyen, Söhret Öznacar

### Repository skeleton
```
NLP-project2/
├── models/
│   ├── lstm.py
├── results/
│   ├── embed_and_pool/     # experimental results for both mean and sum pooling methods
│   ├── embedding_analysis/     # how suitable is pretrained fasttext for tweets?
│   ├── recurrent_experiments/    
├── embed_pool_experiment.py
├── embedding_analysis.py
├── lstm_experiment.py
├── README.md
├── utils.py    # helper functions, mostly taken from course's tutorial

```

### Summary

1. Run *embedding_analysis.py* to explore what FastText captures in TweetEval, hate subset dataset.
2. Run *embed_pool_experiment.py* to explore the embed-and-pool encoder.
3. Run *lstm_experiment.py* to explore the LSTM encoder.

### AI-use disclosure
Generative AI tools were used to create code that helps with training progress tracking, results saving (paths, configurations, csv files), and polishing.