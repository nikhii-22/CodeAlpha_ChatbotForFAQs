import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

nltk.download('punkt')
nltk.download('stopwords')

faq_data = {
    "What is Python?": "Python is a high-level programming language.",
    "What is NLP?": "NLP stands for Natural Language Processing.",
    "What is Machine Learning?": "Machine Learning enables computers to learn from data.",
    "Who developed Python?": "Python was developed by Guido van Rossum.",
    "What is AI?": "AI stands for Artificial Intelligence."
}

questions = list(faq_data.keys())

vectorizer = TfidfVectorizer()
faq_vectors = vectorizer.fit_transform(questions)
while True:
    user_question = input("You: ")

    if user_question.lower() == "exit":
        print("Chatbot: Goodbye!")
        break

    user_vector = vectorizer.transform([user_question])

    similarity = cosine_similarity(user_vector, faq_vectors)

    best_match_index = similarity.argmax()

    answer = faq_data[questions[best_match_index]]

    print("Chatbot:", answer)