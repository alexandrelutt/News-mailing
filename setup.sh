mkdir -p articles summaries

python -m pip install -r requirements.txt || exit 1

python -m nltk.downloader wordnet stopwords punkt_tab
