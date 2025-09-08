# Word Connotation Classifier (Good vs Bad)

---



A lightweight, NumPy-only neural network that predicts whether a **single English word** has a positive (“good”) or negative (“bad”) connotation.  

It uses a simple character-feature MLP, trains with live accuracy/loss plots, and saves a tiny CLI for interactive queries.



## What’s inside



- `train_word_connotation.py` — trains the MLP, shows **live** accuracy & loss, saves `word_connotation_model.npz`

- `word_connotation_cli.py` — CLI to query a trained model for any word

- `word_connotation_dictionary_only_words.csv` — dictionary-only dataset in `word,label` format  

&nbsp; **Download:** [word_connotation_dictionary_only_words.csv](sandbox:/mnt/data/word_connotation_dictionary_only_words.csv)



---



## Quick start



### 1) Install deps

```bash

python3 -m pip install numpy pandas matplotlib

```



---



### 2) Train



Put the three files in the same folder and run:

```bash

python3 train_word_connotation.py

```



---



You’ll see live plots of training/validation accuracy and training loss.

A model file word_connotation_model.npz will be saved in the working directory.



---



### 3) Query (CLI)



After training:



```bash

python3 word_connotation_cli.py perfect grim honest fraud neat

# or interactively:

python3 word_connotation_cli.py

# > perfect

# perfect: good (confidence=0.83)

```



---



### How it works (short)



Featurizer: character counts for a–z, plus word length and underscore count (underscores should be 0 for dictionary words)



Model: 1 hidden layer MLP (ReLU → Softmax), categorical cross-entropy



Plots: live accuracy (train/val) and training loss per epoch



---



### Dataset



File: word_connotation_dictionary_only_words.csv

Format: word,label (labels are good or bad)

Count: ~3,040 real English words (letters a–z only), deduped, no numeric/underscore variants.



Preview (first 10 rows)

```bash

word	    label

abound	    good

abounds	    good

abundance   good

abundant    good

acclaim	    good

abandoned   bad

abduction   bad

abhor	    bad

abhorrent   bad

abrasive    bad



Tip: You can add more rows (same word,label format). Keep to dictionary words for best results.

```



---



### Training tips



If validation accuracy looks too perfect, ensure you’re training on dictionary words (no artificial patterns).



To make learning less trivial, include ambiguous words (e.g., “sick”, “wicked”) and let the model learn context-free priors.



Reduce HIDDEN, LR, or EPOCHS for faster iterations. Increase for more capacity.

