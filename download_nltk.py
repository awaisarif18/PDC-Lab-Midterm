import nltk

print("Downloading 'stopwords' corpus...")
nltk.download('stopwords')
print("Downloading 'punkt' tokenizer...")
nltk.download('punkt', download_dir=nltk.data.find('tokenizers/punkt').path)
print("NLTK data downloaded successfully.")
