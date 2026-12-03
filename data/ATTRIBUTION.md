# Training data attribution and usage notes

Cloud's bundled `data/conversations.jsonl` is a small, original starter set written for this repository. It is not a large knowledge corpus and is not sufficient to make the tiny model a broadly capable assistant.

## Optional CoQA data

`scripts/download_coqa.py` can fetch the CoQA training JSON from the official dataset page and convert it into Cloud's JSONL format. The source dataset includes multiple subcorpora; their source-specific rights and terms are not necessarily the same. The helper defaults to `wikipedia` stories rather than silently combining all sources. Verify the current terms for the dataset and chosen source before training, publishing, or distributing data or model weights. Wikipedia-derived content is generally subject to CC BY-SA attribution and share-alike requirements; check the current source terms and comply with them.

Dataset page and download information: https://stanfordnlp.github.io/coqa/

Dataset paper: S. R. Reddy, D. Chen, and C. D. Manning, “CoQA: A Conversational Question Answering Challenge,” Transactions of the Association for Computational Linguistics, 2019. https://aclanthology.org/Q19-1016/

The downloaded files and converted CoQA JSONL are not committed to this repository. The upstream dataset's source attribution/terms still apply to any derived use; this note is not legal advice.
